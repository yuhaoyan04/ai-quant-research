"""Repair investment/turnover semantics using frozen historical scores only."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import multiprocessing
from pathlib import Path
import json
import os
import shutil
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
import stage_close1d_research_replay as stage
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/invested_budget_v39.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
P37 = ROOT / "data/processed/a_share_advanced_pipeline_v37"


def load(path):
    return json.loads(Path(path).read_text())


def design():
    base = load(
        ROOT / "data/processed/a_share_framework_review_v35/runs/manifest.json"
    )["portfolios"]
    policies = {}
    rows = []
    profiles = {}
    for model in CFG["models"]:
        original = "xgb_final" if model == "xgb" else model
        for variant in CFG["variants"]:
            key = f"v39_{model}__{variant}"
            policy = dict(base[f"v35_{original}__joint_cash_volume_impact"])
            policy.update(source=f"v37_{model}", weight_score_source=f"v37_{model}_raw")
            if variant != "cash_reference":
                policy.update(
                    exposure_mode=None,
                    stock_budget=0.99,
                    capacity_aware_members=variant == "capacity_budget_sell_first",
                    execution_cash_mode=(
                        "window_start"
                        if variant == "budget_window_start"
                        else "sell_first"
                    ),
                )
            policies[key] = policy
            profiles[key] = dict(
                mode="cash_reference" if variant == "cash_reference" else "invested",
                model=model,
                cash_reserve=0.01,
            )
            rows.append(dict(strategy=key, model=model, variant=variant))
    return policies, profiles, rows


def certificates():
    return {
        model: {
            str(y): dict(
                path=str(
                    (
                        P37
                        / f"fold_{y}/calibration"
                        / ("xgb_final.json" if model == "xgb" else "ridge.json")
                    ).relative_to(ROOT)
                ),
                sha256=digest(
                    P37
                    / f"fold_{y}/calibration"
                    / ("xgb_final.json" if model == "xgb" else "ridge.json")
                ),
            )
            for y in CFG["folds"]
        }
        for model in CFG["models"]
    }


def one(year):
    continuous = year is None
    label = "continuous" if continuous else f"fold_{year}"
    source = P37 / label
    root = P / label
    market = root / "market"
    out = root / "backtest"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    if not (market / "manifest.json").exists():
        parent = load(source / "market/manifest.json")
        if parent["holdout_accessed"] or parent["last_session"] != "2024-12-31":
            raise ValueError("Wrong historical market")
        for name, sha in parent["files"].items():
            if name == "market.parquet":
                checked_file(source / "market" / name, sha)
        stage.START = date.fromisoformat(parent["first_session"])
        stage.END = date(2024, 12, 31)
        sessions = pd.DatetimeIndex(parent["sessions"])
        names = {
            f"v37_{model}{suffix}" for model in CFG["models"] for suffix in ["", "_raw"]
        }
        targets, hashes, extra = stage.screened_score_targets(
            source / "scores",
            sessions,
            6000,
            normalize=True,
            names=names,
            complete_decisions=True,
        )
        market.mkdir(parents=True, exist_ok=True)
        stage.write_frame(market / "targets.parquet", targets)
        if not (market / "market.parquet").exists():
            try:
                os.link(source / "market/market.parquet", market / "market.parquet")
            except OSError:
                shutil.copyfile(
                    source / "market/market.parquet", market / "market.parquet"
                )
        write_json(
            market / "manifest.json",
            {
                **parent,
                **extra,
                "score_hashes": hashes,
                "target_rows": len(targets),
                "files": {
                    name: digest(market / name)
                    for name in ["market.parquet", "targets.parquet"]
                },
            },
        )
    policies, profiles, rows = design()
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
    cfg = yaml.safe_load(replay.CONFIG.read_text())
    cfg.update(
        first_mark=(
            stage.START
            if not (market / "manifest.json").exists()
            else date.fromisoformat(load(market / "manifest.json")["first_session"])
        ),
        fold="invested_continuous" if continuous else str(year),
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    control = ROOT / (
        "data/processed/a_share_framework_review_v35/controller"
        if continuous
        else f"data/processed/a_share_final_multifold_v32/fold_{year}/controller"
    )
    inputs = ROOT / (
        "data/processed/a_share_framework_review_v35/inputs"
        if continuous
        else f"data/processed/a_share_portfolio_execution_v34/fold_{year}/inputs"
    )
    print("Invested-budget historical replay", label, len(rows), "accounts", flush=True)
    replay.run(
        market,
        out / "runs",
        6,
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=control,
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=inputs,
        allocation_bundle=out / "allocator.json",
    )


def run():
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        replay.CONFIG,
        replay.EXECUTION_CONFIG,
        ROOT / "scripts/run_close1d_research_replay.py",
        ROOT / "scripts/stage_close1d_research_replay.py",
        ROOT / "config/research_access_policy.yaml",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    files += [
        P37 / f"fold_{year}/calibration" / name
        for year in CFG["folds"]
        for name in ["xgb_final.json", "ridge.json"]
    ]
    for label in [*[f"fold_{y}" for y in CFG["folds"]], "continuous"]:
        files += [
            P37 / label / "scores/manifest.json",
            P37 / label / "market/manifest.json",
        ]
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(ROOT)): digest(f) for f in files},
            follows_user_investment_objective_correction=True,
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
