"""Versioned raw candidate library over all research security-days; no outcome columns read."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import json
import multiprocessing
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import assert_research_dates
from quant_research.rich_factor_library import calculate, pending_catalog
from quant_research.daily_factors_v3 import GROUPS as OLD_GROUPS
from quant_research.feature_expansion import (
    NAMES as V28_NAMES,
    FAMILIES as V28_GROUPS,
    cross_section,
)

OUTPUT = ROOT / "data/processed/a_share_factor_library_v29"
GROUPS = None
FINGERPRINT = None
RTOL = 1e-5
ATOL = 1e-7


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def chunk(job):
    number, indices = job
    path = OUTPUT / "chunks" / f"{number:04d}.parquet"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["fingerprint"] == FINGERPRINT and sha256_file(path) == old["sha256"]:
            return old
    parts = []
    verified = 0
    max_error = 0.0
    catalog = None
    with threadpool_limits(limits=1), np.errstate(all="ignore"):
        for ix in indices:
            for _, s in GROUPS[ix].groupby("qfq_segment_start_session", sort=False):
                s = s.reset_index(drop=True)
                values = calculate(s)
                catalog = values.attrs["catalog"]
                assert not np.isinf(values.to_numpy()).any(), str(s.security_id.iloc[0])
                if ix == indices[0]:
                    reference = calculate(s, reference=True).to_numpy()
                    actual = values.to_numpy()
                    np.testing.assert_allclose(
                        actual,
                        reference,
                        rtol=RTOL,
                        atol=ATOL,
                        equal_nan=True,
                        err_msg=str(s.security_id.iloc[0]),
                    )
                    valid = np.isfinite(reference)
                    verified += int(valid.sum())
                    if valid.any():
                        max_error = max(
                            max_error,
                            float(
                                np.max(
                                    (
                                        abs(actual - reference)
                                        / (ATOL + RTOL * abs(reference))
                                    )[valid]
                                )
                            ),
                        )
                keys = s[["security_id", "trade_date"]].reset_index(drop=True)
                parts.append(
                    pd.concat([keys, values], axis=1).loc[
                        pd.to_datetime(keys.trade_date).ge("2010-01-01")
                    ]
                )
    result = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Discard DataFrame attrs rather than serializing the entire catalog per row group.
    result.attrs = {}
    result.to_parquet(path, index=False, compression="zstd")
    out = {
        "path": str(path.relative_to(OUTPUT)),
        "rows": len(result),
        "sha256": sha256_file(path),
        "fingerprint": FINGERPRINT,
        "verified_finite_cells": verified,
        "maximum_normalized_error": max_error,
    }
    save(receipt, out)
    return out


def old_catalog(names, report):
    formula = {}
    for line in report.splitlines():
        match = re.search(r"\| `([a-z0-9_]+)` \| ([^|]+)", line)
        if match and match.group(1) in names:
            formula.setdefault(match.group(1), match.group(2).strip(" `"))
    group = {name: family for family, fields in OLD_GROUPS.items() for name in fields}
    for family, bases in V28_GROUPS.items():
        for b in bases:
            for n in (20, 60):
                group[f"{b}_{n}d"] = dict(
                    structure="technical",
                    distribution="risk",
                    price_amount="liquidity",
                    bar_shape="technical",
                )[family]
    mapping = {
        "volatility": "risk",
        "quality": "quality_proxy",
        "sentiment": "liquidity",
        "derived": "momentum",
    }
    out = []
    for name in names:
        family = mapping.get(group[name], group[name])
        if name.startswith(("market_beta", "market_residual", "market_relative")):
            family = "market_relation"
        assert name in formula, name
        out.append(
            dict(
                name=name,
                family=family,
                formula=formula[name],
                lookback_observations=None,
                required_fields=[
                    "frozen_v24_daily" if name not in V28_NAMES else "v28_raw_chunks"
                ],
                bounds=None,
                status="computed",
                availability="signal close; usable next exchange session",
                origin="existing_93",
                interpretation=(
                    "Financial ratios remain vendor-availability assumptions"
                    if family in ("quality_proxy", "value")
                    else "Inherited frozen definition; original formula and audits retained"
                ),
            )
        )
    return out


def cross_factors(raw):
    output = {
        name: np.full(len(raw), np.nan)
        for name in [
            "nonlinear_size_residual",
            "value_momentum_interaction",
            "quality_value_interaction",
            "quality_momentum_interaction",
            "size_liquidity_interaction",
            "value_illiquidity_interaction",
        ]
    }
    factors = [
        "earnings_yield_ttm",
        "momentum_120d",
        "roe_proxy",
        "book_to_price_mrq",
        "momentum_60d",
        "log_float_mcap",
        "turnover_mean_20d",
        "amihud_20d",
    ]
    # Use contemporaneously known candidate stocks only, before any label filtering.
    eligible = raw.research_eligible.to_numpy()
    dates = raw.trade_date.to_numpy()
    bounds = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(raw)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        ix = np.arange(a, b)[eligible[a:b]]
        if not len(ix):
            continue
        # Raw interactions do not invent missing components via imputation.
        values = raw.iloc[ix][factors].to_numpy()
        ranked = np.full_like(values, np.nan)
        for j in range(values.shape[1]):
            valid = ~np.isnan(values[:, j])
            n = int(valid.sum())
            if n:
                ranked[valid, j] = (
                    2 * (rankdata(values[valid, j], method="average") - 1) / (n - 1) - 1
                    if n > 1
                    else 0
                )
        r = {name: ranked[:, j] for j, name in enumerate(factors)}
        for name, x, y in [
            ("value_momentum_interaction", "earnings_yield_ttm", "momentum_120d"),
            ("quality_value_interaction", "roe_proxy", "book_to_price_mrq"),
            ("quality_momentum_interaction", "roe_proxy", "momentum_60d"),
            ("size_liquidity_interaction", "log_float_mcap", "turnover_mean_20d"),
            ("value_illiquidity_interaction", "earnings_yield_ttm", "amihud_20d"),
        ]:
            output[name][ix] = r[x] * r[y]
        size = raw.log_float_mcap.iloc[ix].to_numpy()
        valid = np.isfinite(size)
        if valid.sum() >= 3 and np.std(size[valid]) > 1e-12:
            # Standardizing the coordinate leaves span(1,size) unchanged, stabilizes the cube.
            z = (size[valid] - size[valid].mean()) / size[valid].std()
            design = np.column_stack([np.ones(len(z)), z])
            cube = z**3
            output["nonlinear_size_residual"][ix[valid]] = (
                cube - design @ np.linalg.lstsq(design, cube, rcond=None)[0]
            )
    return output


def cross_catalog():
    return [
        dict(
            name="nonlinear_size_residual",
            family="size",
            formula="OLS residual of z(log_float_cap)^3 against [1,z(log_float_cap)] in current eligible cross section",
            required_fields=["log_float_mcap"],
            lookback_observations=1,
            bounds=None,
            status="computed",
            availability="next session",
            origin="new",
            interpretation="Cross-sectional nonlinear size, not a new underlying data source",
        )
    ] + [
        dict(
            name=name,
            family="interactions",
            formula=f"RankAvailable({x})*RankAvailable({y}) within known eligible cross section; missing components stay missing",
            required_fields=[x, y],
            lookback_observations=1,
            bounds=[-1, 1],
            status="computed",
            availability="next session",
            origin="new",
            interpretation="Multiplicative interaction; not independent information",
        )
        for name, x, y in [
            ("value_momentum_interaction", "earnings_yield_ttm", "momentum_120d"),
            ("quality_value_interaction", "roe_proxy", "book_to_price_mrq"),
            ("quality_momentum_interaction", "roe_proxy", "momentum_60d"),
            ("size_liquidity_interaction", "log_float_mcap", "turnover_mean_20d"),
            ("value_illiquidity_interaction", "earnings_yield_ttm", "amihud_20d"),
        ]
    ]


def run():
    global GROUPS, FINGERPRINT
    if (OUTPUT / "manifest.json").exists():
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "executed_builder.py").write_bytes(Path(__file__).read_bytes())
    report = (ROOT / "PROJECT.md").read_text()
    (OUTPUT / "previous_report.md.gz").write_bytes(
        gzip.compress(report.encode(), mtime=0)
    )
    source = ROOT / "data/processed/daily_qfq_amount_verified_v1"
    sm = json.loads((source / "manifest.json").read_text())
    repaired = ROOT / "data/processed/a_share_repaired_research_v24"
    rm = json.loads((repaired / "manifest.json").read_text())
    prepared = ROOT / "data/processed/a_share_seasoned_inputs_repaired_v24"
    pm = json.loads((prepared / "manifest.json").read_text())
    previous = ROOT / "data/processed/a_share_feature_expansion_v28"
    vm = json.loads((previous / "manifest.json").read_text())
    cols = [
        "security_id",
        "trade_date",
        "session_id",
        "qfq_segment_start_session",
        "qfq_log_scale",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "amount",
        "volume",
        "turnover_ratio",
        "pe_ttm",
        "pb_mrq",
        "ps_ttm",
        "pcf_ncf_ttm",
        "canonical_security_day",
        "observed_trade",
    ]
    inputs = []
    source_hashes = {}
    for year in range(2006, 2025):
        rel = f"daily/year={year}/data.parquet"
        p = source / rel
        assert sha256_file(p) == sm["partitions"][rel]["sha256"]
        source_hashes[rel] = sm["partitions"][rel]["sha256"]
        inputs.append(pq.ParquetFile(p).read(columns=cols).to_pandas())
    frame = pd.concat(inputs, ignore_index=True)
    del inputs
    patch = repaired / "provenance/security_after_qfq.parquet"
    fixed = pq.ParquetFile(patch).read(columns=cols).to_pandas()
    frame = pd.concat(
        [frame.loc[~frame.security_id.eq("sz.000018")], fixed], ignore_index=True
    )
    frame = frame.loc[
        frame.canonical_security_day
        & frame.observed_trade
        & frame.qfq_segment_start_session.notna()
    ].copy()
    assert_research_dates(frame.trade_date)
    index = ROOT / "data/a_share_full/benchmark_indices.parquet"
    benchmark = pq.read_table(
        index,
        columns=["trade_date", "close", "pre_close"],
        filters=[
            ("instrument_id", "=", "sh.000300"),
            ("trade_date", ">=", "2006-01-01"),
            ("trade_date", "<", "2025-01-01"),
        ],
    ).to_pandas()
    benchmark["trade_date"] = pd.to_datetime(benchmark.trade_date).dt.date
    assert not benchmark.trade_date.duplicated().any()
    benchmark["market_return"] = benchmark.close / benchmark.pre_close - 1
    benchmark["market_log_index"] = np.log(benchmark.close)
    frame = frame.merge(
        benchmark[["trade_date", "market_return", "market_log_index"]],
        on="trade_date",
        how="left",
        validate="many_to_one",
    ).sort_values(["security_id", "trade_date"])
    FINGERPRINT = {
        "input_hashes": source_hashes,
        "repair_sha256": sha256_file(patch),
        "benchmark_sha256": sha256_file(index),
        "calculator_sha256": sha256_file(
            ROOT / "src/quant_research/rich_factor_library.py"
        ),
        "builder_sha256": sha256_file(Path(__file__)),
    }
    GROUPS = [
        g.reset_index(drop=True) for _, g in frame.groupby("security_id", sort=False)
    ]
    del frame
    template = calculate(GROUPS[0])
    new_meta = template.attrs["catalog"]
    new_names = list(template)
    existing = rm["factor_columns"] + V28_NAMES
    catalog = (
        old_catalog(existing, report)
        + [{**m, "origin": "new"} for m in new_meta]
        + cross_catalog()
    )
    assert len({c["name"] for c in catalog}) == len(catalog)
    save(
        OUTPUT / "catalog.json",
        {
            "computed": catalog,
            "pending_financial": pending_catalog(),
            "source_notes": {
                "BaoStock_profit": "https://baostock.com/mainContent?file=seasonProfit.md",
                "CCI": "https://tulipindicators.org/cci",
                "MFI": "https://tulipindicators.org/mfi",
            },
            "fundamental_source_probe": (
                json.loads((OUTPUT / "source_probe.json").read_text())
                if (OUTPUT / "source_probe.json").exists()
                else {"status": "not_attempted"}
            ),
            "financial_policy": "Existing 4 daily valuation inputs inherit vendor availability assumption. Quarterly statement fields absent; no proxy is relabeled as true statement data.",
        },
    )
    jobs = [
        (i, list(range(j, min(j + 48, len(GROUPS)))))
        for i, j in enumerate(range(0, len(GROUPS), 48))
    ]
    print(
        "Computing",
        len(new_names),
        "time-series additions;",
        len(catalog),
        "total factors;",
        len(jobs),
        "chunks",
        flush=True,
    )
    with threadpool_limits(limits=1), ProcessPoolExecutor(
        max_workers=12, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        receipts = []
        for value in pool.map(chunk, jobs):
            receipts.append(value)
            if len(receipts) % 10 == 0:
                print("Chunks complete", len(receipts), "/", len(jobs), flush=True)
    dataset = ds.dataset([str(OUTPUT / r["path"]) for r in receipts], format="parquet")
    for receipt in vm["chunks"]:
        assert sha256_file(previous / receipt["path"]) == receipt["sha256"]
    old_dataset = ds.dataset(
        [str(previous / r["path"]) for r in vm["chunks"]], format="parquet"
    )
    names = [c["name"] for c in catalog]
    partitions = {}
    coverage = []
    bound_violations = {name: 0 for name in names}
    reference_finite = sum(x["verified_finite_cells"] for x in receipts)
    pa.set_cpu_count(8)
    for year in range(2010, 2025):
        rel = f"daily/year={year}/data.parquet"
        p = repaired / rel
        assert sha256_file(p) == rm["partitions"][rel]["sha256"]
        raw = (
            pq.ParquetFile(p)
            .read(
                columns=[
                    "security_id",
                    "trade_date",
                    "instrument_id",
                    "available_date",
                    *rm["factor_columns"],
                ]
            )
            .to_pandas()
        )
        condition = (ds.field("trade_date") >= pd.Timestamp(f"{year}-01-01")) & (
            ds.field("trade_date") < pd.Timestamp(f"{year+1}-01-01")
        )
        added = dataset.to_table(filter=condition).to_pandas()
        old = old_dataset.to_table(filter=condition).to_pandas()
        raw = raw.merge(
            old, on=["security_id", "trade_date"], how="left", validate="one_to_one"
        ).merge(
            added, on=["security_id", "trade_date"], how="left", validate="one_to_one"
        )
        info = pm["partitions"][str(year)]["files"]["rankx"]
        p = prepared / info["path"]
        assert sha256_file(p) == info["sha256"]
        eligible = (
            pq.ParquetFile(p).read(columns=["security_id", "trade_date"]).to_pandas()
        )
        eligible["research_eligible"] = True
        raw = raw.merge(
            eligible,
            on=["security_id", "trade_date"],
            how="left",
            validate="one_to_one",
        )
        raw["research_eligible"] = raw.research_eligible.fillna(False).astype(bool)
        raw = raw.sort_values(["trade_date", "security_id"], ignore_index=True)
        extras = cross_factors(raw)
        for key, value in extras.items():
            raw[key] = value
        x = raw[names].to_numpy()
        assert not np.isinf(x).any(), "Unexpected infinities in source or calculation"
        for j, item in enumerate(catalog):
            col = x[:, j]
            selected = col[raw.research_eligible.to_numpy()]
            valid = np.isfinite(col)
            coverage.append(
                dict(
                    year=year,
                    name=item["name"],
                    family=item["family"],
                    rows=len(raw),
                    finite=int(valid.sum()),
                    screened_rows=len(selected),
                    screened_finite=int(np.isfinite(selected).sum()),
                    missing=int(np.isnan(col).sum()),
                    infinite=int(np.isinf(col).sum()),
                )
            )
            if item.get("bounds") is not None:
                lo, hi = item["bounds"]
                bad = np.zeros(len(col), bool)
                if lo is not None:
                    bad |= col < lo - 1e-7
                if hi is not None:
                    bad |= col > hi + 1e-7
                bound_violations[item["name"]] += int((valid & bad).sum())
        path = OUTPUT / f"raw/year={year}/data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path, index=False, compression="zstd", row_group_size=65536)
        partitions[str(year)] = {
            "path": str(path.relative_to(OUTPUT)),
            "rows": len(raw),
            "screened_rows": int(raw.research_eligible.sum()),
            "sha256": sha256_file(path),
        }
        print(
            "Wide raw library",
            year,
            len(raw),
            "rows",
            len(names),
            "factors",
            flush=True,
        )
    assert not any(bound_violations.values()), {
        k: v for k, v in bound_violations.items() if v
    }
    pd.DataFrame(coverage).to_csv(OUTPUT / "coverage.csv", index=False)
    result = {
        "protocol": "rich_factor_library_v29",
        "holdout_accessed": False,
        "labels_read": False,
        "research_end_exclusive": "2025-01-01",
        "first_date": "2010-01-04",
        "preheat_start": "2006-01-04",
        "factor_columns": names,
        "factors": len(names),
        "existing": len(existing),
        "new": len(names) - len(existing),
        "families": dict(Counter(c["family"] for c in catalog)),
        "pending_statement_factors": len(pending_catalog()),
        "partitions": partitions,
        "rows": sum(p["rows"] for p in partitions.values()),
        "screened_rows": sum(p["screened_rows"] for p in partitions.values()),
        "raw_imputation": False,
        "selection_training_end_exclusive": "2020-01-01",
        "independent_backend_verified_finite_cells": reference_finite,
        "maximum_normalized_error": max(
            r["maximum_normalized_error"] for r in receipts
        ),
        "bound_violations": bound_violations,
        "fingerprint": FINGERPRINT,
        "parent_daily_manifest_sha256": sha256_file(repaired / "manifest.json"),
        "v28_manifest_sha256": sha256_file(previous / "manifest.json"),
        "catalog_sha256": sha256_file(OUTPUT / "catalog.json"),
        "chunks": receipts,
    }
    save(OUTPUT / "manifest.json", result)


if __name__ == "__main__":
    run()
