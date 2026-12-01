"""Build train-only diagnostics and export reusable, outcome-free feature selections."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.feature_expansion import cross_section
from quant_research.factor_pool_selection import select

P = ROOT / "data/processed/a_share_factor_library_v29"


def diagnose():
    if (P / "training_diagnostics.json").exists():
        return
    manifest = json.loads((P / "manifest.json").read_text())
    catalog = json.loads((P / "catalog.json").read_text())["computed"]
    names = manifest["factor_columns"]
    samples = []
    dates = []
    rng = np.random.default_rng(42)
    rows = 0
    finite = np.zeros(len(names), dtype=np.int64)
    constants = np.zeros(len(names), dtype=np.int64)
    days = 0
    for year, part in sorted(manifest["partitions"].items()):
        if int(year) >= 2020:
            continue
        path = P / part["path"]
        assert sha256_file(path) == part["sha256"]
        frame = pq.read_table(
            path,
            columns=["trade_date", "research_eligible", *names],
            filters=[
                ("research_eligible", "=", True),
                ("trade_date", "<", pd.Timestamp("2020-01-01")),
            ],
        ).to_pandas()
        values = frame[names].to_numpy()
        finite += np.isfinite(values).sum(axis=0)
        rows += len(frame)
        day = frame.trade_date.to_numpy()
        bounds = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(day)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            ranks = cross_section(values[a:b], "rankx")
            constants += np.ptp(ranks, axis=0) < 1e-12
            days += 1
            ix = np.sort(rng.choice(b - a, min(128, b - a), replace=False))
            samples.append(ranks[ix].astype(np.float32))
            dates.extend([day[a]] * len(ix))
        print("Training-only diagnostics", year, len(frame), flush=True)
    matrix = np.concatenate(samples)
    corr = np.corrcoef(matrix, rowvar=False)
    # A globally constant feature carries no ranking information, so exclude it explicitly.
    diag = pd.DataFrame(
        {
            "name": names,
            "family": [m["family"] for m in catalog],
            "training_rows": rows,
            "training_finite": finite,
            "training_coverage": finite / rows,
            "constant_date_fraction": constants / days,
        }
    )
    diag.to_csv(P / "training_quality.csv", index=False)
    np.savez_compressed(
        P / "training_rankx_correlations.npz", names=np.asarray(names), correlation=corr
    )
    sample_frame = pd.DataFrame(matrix, columns=names)
    sample_frame.insert(0, "trade_date", dates)
    sample_frame.to_parquet(P / "training_rankx_sample.parquet", index=False)
    report = {
        "holdout_accessed": False,
        "uses_outcomes": False,
        "training_end_exclusive": "2020-01-01",
        "training_rows": rows,
        "training_dates": days,
        "sample_rows": len(matrix),
        "sample_max_per_day": 128,
        "maximum_sample_date": str(max(dates)),
        "random_seed": 42,
        "catalog_sha256": sha256_file(P / "catalog.json"),
        "manifest_sha256": sha256_file(P / "manifest.json"),
        "sampling": "Rank each entire known eligible cross section after same-date median/zero fill, then sample at most 128 stocks per day. No target-dependent row filter.",
    }
    (P / "training_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


def export(families=None, minimum=0.8, maximum=0.98, cap=None, output=None):
    diagnose()
    catalog = json.loads((P / "catalog.json").read_text())["computed"]
    quality = pd.read_csv(P / "training_quality.csv").set_index("name")
    data = np.load(P / "training_rankx_correlations.npz")
    names = data["names"].tolist()
    coverage = quality.training_coverage.to_dict()
    result = select(
        catalog,
        coverage,
        names,
        data["correlation"],
        families=families,
        minimum_coverage=minimum,
        maximum_correlation=maximum,
        max_per_family=cap,
    )
    constant = quality.index[quality.constant_date_fraction.eq(1)].tolist()
    for name in constant:
        if name in result["selected"]:
            result["selected"].remove(name)
            result["excluded"][name] = "constant_on_every_training_date"
    from collections import Counter

    byname = {m["name"]: m for m in catalog}
    result["family_counts"] = dict(
        Counter(byname[n]["family"] for n in result["selected"])
    )
    result.update(
        fit_end_exclusive="2020-01-01",
        pool_manifest_sha256=sha256_file(P / "manifest.json"),
        training_diagnostics_sha256=sha256_file(P / "training_diagnostics.json"),
        families_requested=families,
        max_per_family=cap,
    )
    output = output or P / "selections/train_pruned_rankx.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    if (P / "release.json").exists() and output.exists():
        if yaml.safe_load(output.read_text()) != result:
            raise ValueError(
                "Published selection is immutable; choose a new --output path"
            )
        print("Published selection unchanged:", output)
        return result
    output.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False))
    print(
        "Selected", len(result["selected"]), "/", len(names), "->", output, flush=True
    )
    return result


def audit_selections():
    quality = pd.read_csv(P / "training_quality.csv").set_index("name")
    data = np.load(P / "training_rankx_correlations.npz")
    names = data["names"].tolist()
    corr = data["correlation"]
    checks = {}
    for path in sorted((P / "selections").glob("*.yaml")):
        m = yaml.safe_load(path.read_text())
        ix = [names.index(n) for n in m["selected"]]
        x = abs(corr[np.ix_(ix, ix)]).copy()
        np.fill_diagonal(x, 0)
        assert (
            quality.loc[m["selected"], "training_coverage"] >= m["minimum_coverage"]
        ).all()
        if m["maximum_absolute_training_rankx_correlation"] is not None:
            assert np.nanmax(x) < m["maximum_absolute_training_rankx_correlation"]
        assert not m["uses_outcomes"] and m["fit_end_exclusive"] == "2020-01-01"
        assert m["pool_manifest_sha256"] == sha256_file(P / "manifest.json")
        assert m["training_diagnostics_sha256"] == sha256_file(
            P / "training_diagnostics.json"
        )
        checks[path.stem] = {
            "selected": len(ix),
            "minimum_training_coverage": float(
                quality.loc[m["selected"], "training_coverage"].min()
            ),
            "maximum_absolute_rankx_correlation": float(np.nanmax(x)),
        }
    if (P / "release.json").exists():
        print("Selection checks passed; published audit retained unchanged.")
        return checks
    (P / "selection_audit.json").write_text(
        json.dumps(
            {
                "checks": checks,
                "uses_outcomes": False,
                "maximum_training_date": "2019-12-31",
            },
            indent=2,
        )
        + "\n"
    )
    print("Independent selection checks passed", len(checks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--families", nargs="+")
    p.add_argument("--minimum-coverage", type=float, default=0.8)
    p.add_argument("--maximum-correlation", type=float, default=0.98)
    p.add_argument(
        "--no-correlation-pruning",
        action="store_true",
        help="Keep correlated definitions, e.g. when designing raw/z-score model inputs.",
    )
    p.add_argument("--max-per-family", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    if a.audit_only:
        audit_selections()
    else:
        export(
            a.families,
            a.minimum_coverage,
            None if a.no_correlation_pruning else a.maximum_correlation,
            a.max_per_family,
            a.output,
        )
