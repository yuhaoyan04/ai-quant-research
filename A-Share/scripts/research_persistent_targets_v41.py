"""Retry portfolio intentions while expiring broker orders; historical diagnostic only."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import multiprocessing
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import (
    freeze_plan,
    digest,
    checked_file,
    verify_cached_bundle,
)
from fit_rich_factor_study import write_json
from research_invested_budget_v39 import P as PARENT, design, certificates, load
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/persistent_targets_v41.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]


def one(year):
    label = "continuous" if year is None else f"fold_{year}"
    parent = PARENT / label
    out = P / label / "backtest"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    oldpol, oldprof, _ = design()
    policies = {}
    profiles = {}
    rows = []
    for model in CFG["models"]:
        key = f"v41_{model}__persistent_target_sell_first"
        original = f"v39_{model}__budget_sell_first"
        policies[key] = {
            **oldpol[original],
            "carry_target_intents": True,
            "intent_horizon_sessions": 5,
            "adaptive_min": 50,
            "max_account_name_weight": 0.02,
        }
        profiles[key] = oldprof[original]
        rows.append(
            dict(strategy=key, model=model, variant="persistent_target_sell_first")
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).to_csv(out / "design.csv", index=False)
    write_json(
        out / "allocator.json",
        dict(
            adapter_type="invested_v39",
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            profiles=profiles,
            certificates=certificates(),
        ),
    )
    cfg = yaml.safe_load((parent / "backtest/replay.yaml").read_text())
    cfg["fold"] = "persistent_" + str(year)
    (out / "replay.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Persistent intention replay", label, flush=True)
    replay.run(
        parent / "market",
        out / "runs",
        2,
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=ROOT
        / (
            "data/processed/a_share_framework_review_v35/controller"
            if year is None
            else f"data/processed/a_share_final_multifold_v32/fold_{year}/controller"
        ),
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=ROOT
        / (
            "data/processed/a_share_framework_review_v35/inputs"
            if year is None
            else f"data/processed/a_share_portfolio_execution_v34/fold_{year}/inputs"
        ),
        allocation_bundle=out / "allocator.json",
    )


def run():
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        ROOT / "scripts/research_invested_budget_v39.py",
        ROOT / "scripts/run_close1d_research_replay.py",
        PARENT / "audit.json",
        PARENT / "registered_plan.json",
        ROOT / "data/processed/a_share_stable_invested_budget_v40/audit.json",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(ROOT)): digest(f) for f in files},
            holdout_accessed=False,
        ),
    )
    for f in files:
        if f.suffix in [".py", ".yaml"]:
            target = P / "executed_sources" / f.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(f.read_bytes())
            checked_file(target, digest(f))
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, CFG["folds"]))
    one(None)


if __name__ == "__main__":
    run()
