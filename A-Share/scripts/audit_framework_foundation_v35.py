"""Revalidate current input lineage, all training masks and missing-label bias.

No held-out outcomes are loaded. Existing formula/minute audit receipts are
reused only after matching the reviewed manifest and underlying file hashes.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quant_research.ingest import ROOT
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from quant_research.research_review import (
    checked_file,
    digest,
    validate_training_segments,
)
from fit_rich_factor_study import write_json
from research_framework_review_v35 import CFG, P, P32, P33, P34, load


def run():
    require_sealed_research_policy(CFG)
    P.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data/processed/a_share_repaired_research_v24"
    prepared = ROOT / "data/processed/a_share_seasoned_inputs_repaired_v24"
    labels = ROOT / "data/processed/a_share_platform_labels_v28"
    im = load(P32 / "inputs/manifest.json")
    checked_file(prepared / "manifest.json", im["fingerprint"]["prepared_sha256"])
    checked_file(labels / "manifest.json", im["fingerprint"]["labels_sha256"])
    pm, dm, lm = [load(p / "manifest.json") for p in [prepared, source, labels]]
    prior = load(source / "audit.json")
    checked_file(source / "manifest.json", prior["daily_manifest_sha256"])
    checked_file(prepared / "manifest.json", prior["prepared_manifest_sha256"])
    checked_file(ROOT / "scripts/audit_repaired_research.py", prior["runner_sha256"])
    label_audit = load(labels / "audit.json")
    checked_file(labels / "manifest.json", label_audit["labels_manifest_sha256"])
    checked = 0
    for year in range(2010, 2025):
        rel = f"daily/year={year}/data.parquet"
        checked_file(source / rel, dm["partitions"][rel]["sha256"])
        for record in pm["partitions"][str(year)]["files"].values():
            checked_file(prepared / record["path"], record["sha256"])
            checked += 1
        record = lm["partitions"][str(year)]
        checked_file(labels / record["path"], record["sha256"])
        checked += 2
    for name, expected in im["files"].items():
        checked_file(P32 / "inputs" / name, expected)
        checked += 1
    ctx = np.load(P32 / "inputs/context.npz")
    dates = ctx["dates"].astype("datetime64[D]")
    assert_research_dates(dates)
    columns = yaml.safe_load(
        (ROOT / "config/final_factor_columns_v32.yaml").read_text()
    )["factor_columns"]
    if columns != im["factor_columns"] or columns != pm["factor_columns"]:
        raise ValueError("Declared factor columns do not match fitted inputs")
    x = np.load(P32 / "inputs/rankx.npy", mmap_mode="r")
    if x.shape != (len(dates), len(columns)):
        raise ValueError("RankX dimensions do not match key/feature receipt")
    cells = 0
    for left in range(0, len(x), 250_000):
        block = x[left : left + 250_000]
        if not np.isfinite(block).all() or (abs(block) > 1 + 1e-12).any():
            raise ValueError("RankX contains missing/illegal/unbounded inputs")
        cells += block.size
    mask_rows = []
    for year in CFG["folds"]:
        cut = np.datetime64(f"{year}-01-01")
        expected = dates < cut
        for h in [1, 5]:
            expected &= (
                np.isfinite(ctx[f"y{h}"])
                & ~np.isnat(ctx[f"known{h}"])
                & (ctx[f"known{h}"] < cut)
            )
        actual = np.load(P32 / "inputs" / f"mask_{year}.npy")
        if not np.array_equal(actual, expected):
            raise ValueError(f"Incorrect maturity/purge mask: {year}")
        mask_rows.append(
            dict(
                year=year,
                train_rows=int(actual.sum()),
                last_signal=str(dates[actual].max()),
                last_known5=str(ctx["known5"][actual].max()),
                train_test_overlap=int((actual & (dates >= cut)).sum()),
            )
        )
        for model in CFG["models"]:
            root = P32 / f"fold_{year}"
            receipt = load(root / f"fit_cache/{model}.json")
            checked_file(
                P32 / "inputs/manifest.json", receipt["fingerprint"]["inputs_sha256"]
            )
            checked_file(root / f"models/{model}.joblib", receipt["model_sha256"])
            checked_file(root / f"fit_cache/{model}.npz", receipt["sha256"])
            if receipt["warnings"]:
                raise ValueError(f"Unreviewed fit warnings in {year}/{model}")
        for root in [P33 / f"fold_{year}/scores", P34 / f"fold_{year}/inputs"]:
            receipt = load(root / "manifest.json")
            entry = "scores" if "scores" in receipt else "market_views"
            checked_file(root / receipt[entry]["path"], receipt[entry]["sha256"])
        cm = load(P32 / f"fold_{year}/controller/manifest.json")
        validate_training_segments(pd.to_datetime([f"{year}-01-02"]), cm)
    # Evaluation-only diagnostic. Never drop missing-Y candidates at prediction.
    # Exclude structural right-censoring using the actual observed session calendar.
    sessions = np.unique(dates)
    observed_horizon = dates <= sessions[-8]  # t+1 entry, t+6 exit, t+7 availability
    rank = x[:, columns.index("amount_mean_20d")]
    decile = np.minimum(9, np.maximum(0, np.floor((rank + 1) * 5))).astype(np.int8) + 1
    diagnostic = pd.DataFrame(
        dict(
            year=dates.astype("datetime64[Y]").astype(int) + 1970,
            liquidity_decile=decile,
            missing=~np.isfinite(ctx["y5"]),
            eligible=observed_horizon,
        )
    )
    by_decile = (
        diagnostic.loc[diagnostic.eligible]
        .groupby(["year", "liquidity_decile"])
        .missing.agg(["size", "sum", "mean"])
        .reset_index()
    )
    by_decile.rename(
        columns={"size": "samples", "sum": "missing_labels", "mean": "missing_rate"}
    ).to_csv(P / "label_missingness.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(P / "purge_recheck.csv", index=False)
    write_json(
        P / "foundation_audit.json",
        dict(
            holdout_accessed=False,
            rankx_cells=int(cells),
            rows=len(dates),
            factors=len(columns),
            verified_input_files=checked,
            purged_folds=mask_rows,
            label_composition_identities=label_audit["return_composition"],
            prior_formula_audit_sha256=digest(source / "audit.json"),
            label_audit_sha256=digest(labels / "audit.json"),
            labels_missing_without_right_censoring=int(
                diagnostic.loc[observed_horizon, "missing"].sum()
            ),
            non_censored_samples=int(observed_horizon.sum()),
            scope="Checksums bind prior independent formula audits to reviewed partitions; this is not a new proof of vendor PIT or exact corporate-action economics.",
            source_sha256=digest(Path(__file__)),
        ),
    )
    print("Foundation and five purge masks verified", cells, "RankX cells", flush=True)


if __name__ == "__main__":
    run()
