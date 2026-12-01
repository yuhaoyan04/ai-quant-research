"""Canonical replays for a fold whose first workers used the pilot solver."""

from datetime import date
import json
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from research_portfolio_execution_v34 import CFG, P, PARENT, design
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay


def replay_uniform(task):
    year, workers, pilot = task
    root = P / f"fold_{year}"
    out = root / "backtest_uniform_solver"
    if (out / "runs/manifest.json").exists():
        return
    scores = ROOT / f"data/processed/a_share_market_allocation_v33/fold_{year}/scores"
    stage_fold(year, root / "market", scores)
    ref = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    common = {**ref["base"], **ref["buffer_on"]}
    common.update(
        volatility_weight_power=1,
        exposure_mode="external_ridge",
        fee_scope="child",
        expire_window_orders=True,
        execution_cash_mode="window_start",
        average_fill_price=True,
        half_spread_tick_floor=0.5,
    )
    rows = design(year)
    if pilot:
        rows = [
            r
            for r in rows
            if r["model"] == "xgb_final" and r["execution"] == "volume_impact"
        ]
    policies = {
        r["strategy"]: {"source": r["source"], **common, **r["settings"]} for r in rows
    }
    out.mkdir(exist_ok=True)
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).drop(columns="settings").to_csv(out / "design.csv", index=False)
    m = json.loads((root / "market/manifest.json").read_text())
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(first_mark=date.fromisoformat(m["first_session"]), fold=str(year))
    (out / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Replay v34", year, "pilot", pilot, "cases", len(rows), flush=True)
    replay.run(
        root / "market",
        out / "runs",
        workers,
        ROOT / ref["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=PARENT / f"fold_{year}/controller",
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=root / "inputs",
    )


if __name__ == "__main__":
    path = P / "numerical_retry_audit.json"
    if path.exists():
        m = json.loads(path.read_text())
        for year in sorted({r[0] for r in m["affected_cases"]}):
            replay_uniform((year, 12, False))
        print("Uniform solver replays complete", flush=True)
