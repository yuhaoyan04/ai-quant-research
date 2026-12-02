"""Explicitly registered follow-up; never overwrites the original 138 cases."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import multiprocessing
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import digest, freeze_plan, verify_cached_bundle
from fit_rich_factor_study import write_json
from research_advanced_pipeline_v37 import P as PARENT, CFG as PARENT_CFG, load, design
from stage_close1d_research_replay import screened_score_targets
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/advanced_return_units_v37.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]


def one(year):
    continuous = year is None
    source = PARENT / ("continuous" if continuous else f"fold_{year}")
    root = P / ("continuous" if continuous else f"fold_{year}")
    out = root / "backtest"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    parentmarket = source / "market"
    market = root / "market"
    if not (market / "manifest.json").exists():
        # The parent market file is already point-time bounded; do not copy the lake.
        import stage_close1d_research_replay as stage

        pm = load(parentmarket / "manifest.json")
        sessions = pd.DatetimeIndex(pm["sessions"])
        stage.START = sessions[0].date()
        stage.END = sessions[-1].date()
        names = {f"v37_{n}{suffix}" for n in CFG["sources"] for suffix in ["", "_raw"]}
        scores, hashes, extra = screened_score_targets(
            source / "scores",
            sessions,
            6000,
            normalize=True,
            names=names,
            complete_decisions=True,
        )
        market.mkdir(parents=True, exist_ok=True)
        stage.write_frame(market / "targets.parquet", scores)
        # Immutable market reuse via a hard link where available, copying otherwise.
        import os, shutil

        try:
            os.link(parentmarket / "market.parquet", market / "market.parquet")
        except OSError:
            shutil.copyfile(parentmarket / "market.parquet", market / "market.parquet")
        receipt = {
            **pm,
            **extra,
            "score_hashes": hashes,
            "target_rows": len(scores),
            "files": {
                n: digest(market / n) for n in ["targets.parquet", "market.parquet"]
            },
        }
        write_json(market / "manifest.json", receipt)
    policies, profiles, rows = design(continuous)
    allowed = {"legacy", "pca10", "pca08"} if continuous else {"legacy", "pca10"}
    rows = [
        r for r in rows if r["model"] in CFG["sources"] and r["allocation"] in allowed
    ]
    chosen = {r["strategy"] for r in rows}
    policies = {
        k: {**v, "qp_alpha_shrinkage": CFG["alpha_shrinkage"]}
        for k, v in policies.items()
        if k in chosen
    }
    profiles = {k: v for k, v in profiles.items() if k in chosen}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "design.csv", index=False)
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    write_json(
        out / "allocator.json",
        dict(
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            risk=dict(
                path=str((PARENT / "statistical_risk.npz").relative_to(ROOT)),
                sha256=digest(PARENT / "statistical_risk.npz"),
            ),
            profiles=profiles,
        ),
    )
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(
        first_mark=date.fromisoformat(load(market / "manifest.json")["first_session"]),
        fold="units_continuous" if continuous else str(year),
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    reference = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Return-unit follow-up", year, "cases", len(rows), flush=True)
    replay.run(
        market,
        out / "runs",
        6,
        ROOT / reference["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=ROOT
        / (
            "data/processed/a_share_framework_review_v35/controller"
            if continuous
            else f"data/processed/a_share_final_multifold_v32/fold_{year}/controller"
        ),
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=ROOT
        / (
            "data/processed/a_share_framework_review_v35/inputs"
            if continuous
            else f"data/processed/a_share_portfolio_execution_v34/fold_{year}/inputs"
        ),
        allocation_bundle=out / "allocator.json",
    )


def run():
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        PARENT / "registered_plan.json",
        PARENT / "prediction_diagnostics_receipt.json",
        ROOT / "scripts/research_advanced_pipeline_v37.py",
        ROOT / "scripts/run_close1d_research_replay.py",
    ]
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(p.relative_to(ROOT)): digest(p) for p in files},
            follows_initial_diagnostics=True,
        ),
    )
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, CFG["folds"]))
    # Parent continuous market may still be materializing; wait only within this turn.
    import time

    while not (PARENT / "continuous/market/manifest.json").exists():
        time.sleep(5)
    one(None)


if __name__ == "__main__":
    run()
