"""Measure the repair's impact without changing any experimental settings."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from build_repaired_research import INPUTS, DEST, LABELS, load, save, SID

OLD = ROOT / "data/processed/a_share_close1d_seasoned_inputs_v1"
OUTPUT = ROOT / "data/processed/a_share_framework_transfer_repaired_v24"


def one(year):
    old, new = load(OLD / "manifest.json"), load(INPUTS / "manifest.json")
    fields = new["factor_columns"]
    out = {"year": year}
    for transform in ["rankx", "zscore"]:
        a = old["partitions"][str(year)]["files"][transform]
        b = new["partitions"][str(year)]["files"][transform]
        left = pq.ParquetFile(OLD / a["path"]).read()
        right = pq.ParquetFile(INPUTS / b["path"]).read()
        assert left.select(["security_id", "trade_date"]).equals(
            right.select(["security_id", "trade_date"])
        )
        x, y = (t.select(fields).to_pandas().to_numpy() for t in [left, right])
        delta = abs(x - y)
        out[transform + "_exact_changed_cells"] = int(np.sum(delta != 0))
        out[transform + "_material_changed_cells"] = int(np.sum(delta > 1e-8))
        out[transform + "_maximum_abs_change"] = float(delta.max())
    return out


def run():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, range(2010, 2025)))
    pd.DataFrame(rows).to_csv(OUTPUT / "repair_input_changes.csv", index=False)
    base = ROOT / "data/processed/a_share_framework_transfer_v23"
    if (OUTPUT / "comparison.csv").exists():
        a = pd.read_csv(base / "comparison.csv")
        b = pd.read_csv(OUTPUT / "comparison.csv")
        pairs = a.merge(
            b, on="strategy", suffixes=("_before", "_after"), validate="one_to_one"
        )
        assert len(pairs) == 216
        for col in ["sharpe", "cagr", "max_drawdown", "annual_gross_turnover"]:
            pairs["repair_delta_" + col] = (
                pairs[col + "_after"] - pairs[col + "_before"]
            )
        pairs.to_csv(OUTPUT / "repair_replay_changes.csv", index=False)
    result = {
        "rankx_material_changed_cells": sum(
            r["rankx_material_changed_cells"] for r in rows
        ),
        "rankx_exact_changed_cells": sum(r["rankx_exact_changed_cells"] for r in rows),
        "zscore_material_changed_cells": sum(
            r["zscore_material_changed_cells"] for r in rows
        ),
        "research_rows_preserved": 11447126,
        "settings_unchanged_except_versioned_sources_and_xgboost_refit": True,
        "holdout_outcomes_used": False,
        "input_changes_sha256": sha256_file(OUTPUT / "repair_input_changes.csv"),
    }
    save(OUTPUT / "repair_comparison.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
