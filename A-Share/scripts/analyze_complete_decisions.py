"""Audit complete research-period decisions independently of future label availability."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
import analyze_execution_operations as ops
import run_close5d_liquidity as footprint

P = ROOT / "data/processed/a_share_complete_decisions_v27"
OLD = ROOT / "data/processed/a_share_execution_spread_v26"


def run():
    manifest = json.loads((P / "runs/manifest.json").read_text())
    market = json.loads((P / "market/manifest.json").read_text())
    assert market["complete_decisions"] and not manifest["holdout_accessed"]
    assert manifest["last_mark"] == "2024-12-31"
    for name, digest in manifest["files"].items():
        assert sha256_file(P / "runs" / name) == digest
    design = pd.read_csv(P / "design.csv")
    assert len(design) == 9
    ops.P = P
    ops.POLICIES = manifest["portfolios"]
    ops.SPREAD_STUDY = False
    with ProcessPoolExecutor(max_workers=8) as pool:
        checks = list(pool.map(ops.audit_case, design.to_dict("records")))
    footprint.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    footprint.LIQUIDITY = footprint.daily_liquidity()
    with ProcessPoolExecutor(max_workers=8) as pool:
        pieces = list(
            pool.map(footprint.footprint, [(P, "runs", s) for s in design.strategy])
        )
    stats = (
        pd.read_csv(P / "runs/summary.csv")
        .merge(design, on="strategy")
        .merge(
            pd.DataFrame([a for a, b in pieces]).drop(columns="phase"), on="strategy"
        )
    )
    stats.to_csv(P / "comparison.csv", index=False)
    before = (
        pd.read_csv(OLD / "comparison.csv")
        .query("variant == 'half_tick'")
        .set_index("model")
    )
    change = []
    for r in stats.itertuples():
        for name in ["nav", "positions", "orders", "fills", "sleeves"]:
            a = pd.read_parquet(OLD / "runs" / r.strategy / f"{name}.parquet")
            b = pd.read_parquet(P / "runs" / r.strategy / f"{name}.parquet")
            a = a.loc[
                pd.to_datetime(a.trade_date) < pd.Timestamp("2024-12-30")
            ].reset_index(drop=True)
            b = b.loc[
                pd.to_datetime(b.trade_date) < pd.Timestamp("2024-12-30")
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        orders = pd.read_parquet(P / "runs" / r.strategy / "orders.parquet")
        assert pd.to_datetime(orders.trade_date).max() == pd.Timestamp("2024-12-31")
        change.append(
            dict(
                model=r.model,
                old_sharpe=before.loc[r.model, "sharpe"],
                new_sharpe=r.sharpe,
                delta_sharpe=r.sharpe - before.loc[r.model, "sharpe"],
                old_cagr=before.loc[r.model, "cagr"],
                new_cagr=r.cagr,
            )
        )
    pd.DataFrame(change).to_csv(P / "boundary_effects.csv", index=False)
    receipt = {
        "cases": 9,
        "sessions": 1212,
        "fills": sum(x["fills"] for x in checks),
        "orders": sum(x["orders"] for x in checks),
        "lifecycle_events": sum(x["lifecycle_events"] for x in checks),
        "all_five_prefix_ledgers_exact_before": "2024-12-30",
        "additional_decision_dates": ["2024-12-30", "2024-12-31"],
        "last_execution": "2024-12-31",
        "holdout_outcomes_used": False,
        "runs_manifest_sha256": sha256_file(P / "runs/manifest.json"),
        "market_manifest_sha256": sha256_file(P / "market/manifest.json"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (P / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        stats[["model", "sharpe", "cagr", "max_drawdown"]].to_string(index=False),
        flush=True,
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    run()
