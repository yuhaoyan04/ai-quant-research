"""Matched factor-risk/cash allocation and stock-aware execution scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import multiprocessing
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/portfolio_execution_v34.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
PARENT = ROOT / CFG["parent"]


def prepare(year):
    root = P / f"fold_{year}"
    root.mkdir(parents=True, exist_ok=True)
    inputs = root / "inputs"
    if (inputs / "manifest.json").exists():
        return
    parent = PARENT / f"fold_{year}/controller"
    old = json.loads((parent / "manifest.json").read_text())
    assert old["last_label_known"] < f"{year}-01-01"
    market = ROOT / "data/processed/a_share_market_exposure_scores_repaired_v24"
    m = json.loads((market / "manifest.json").read_text())
    audit = json.loads((market / "reconstruction_audit.json").read_text())
    assert sha(market / "audit_context.parquet") == audit["context_sha256"]
    frame = pd.read_parquet(market / "audit_context.parquet")[m["context_columns"]]
    assert frame.index.max() < pd.Timestamp("2025-01-01")
    x = (
        (frame.fillna(pd.Series(old["medians"])) - pd.Series(old["means"]))
        / pd.Series(old["scales"])
    ).clip(-8, 8)
    model = joblib.load(parent / "ridge.joblib")
    pred = model.predict(x.to_numpy())
    mask = frame.index >= pd.Timestamp(f"{year}-01-01")
    inputs.mkdir(exist_ok=True)
    pd.DataFrame(
        dict(trade_date=frame.index[mask], market_mean5d=pred[mask])
    ).to_parquet(inputs / "market_views.parquet", index=False)
    write_json(
        inputs / "manifest.json",
        dict(
            holdout_accessed=False,
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=old["last_label_known"],
            source_model_sha256=sha(parent / "ridge.joblib"),
            source_controller_sha256=sha(parent / "manifest.json"),
            risk_cache=dict(
                path=str((P / "risk_inputs.npz").relative_to(ROOT)),
                sha256=sha(P / "risk_inputs.npz"),
            ),
            market_views=dict(
                path="market_views.parquet", sha256=sha(inputs / "market_views.parquet")
            ),
        ),
    )


def design(year):
    rows = []
    for model in CFG["models"]:
        for allocation in CFG["allocations"]:
            for execution, settings in CFG["execution_scenarios"].items():
                changes = dict(settings)
                if allocation != "reference":
                    changes.update(
                        weighting=(
                            "stock_cash_qp"
                            if allocation == "stock_qp"
                            else "joint_cash_qp"
                        ),
                        weight_score_source=f"v33_{year}_{model}_raw",
                        output_transform="raw",
                        volatility_weight_power=0,
                        optimizer_risk_aversion=CFG["optimizer"]["risk_aversion"],
                        qp_alpha_shrinkage=CFG["optimizer"]["alpha_shrinkage"],
                        qp_market_shrinkage=CFG["optimizer"]["market_shrinkage"],
                        optimizer_turnover_bps=CFG["optimizer"][
                            (
                                "sticky_turnover_penalty_bps"
                                if allocation == "joint_sticky"
                                else "turnover_penalty_bps"
                            )
                        ],
                    )
                if allocation in ["joint_cash", "joint_sticky"]:
                    changes["weight_band"] = 0.0
                rows.append(
                    dict(
                        model=model,
                        allocation=allocation,
                        execution=execution,
                        strategy=f"v34_{year}_{model}__{allocation}_{execution}",
                        source=f"v33_{year}_{model}",
                        settings=changes,
                    )
                )
    return rows


def one(task):
    year, workers, pilot = task
    root = P / f"fold_{year}"
    out = root / ("pilot" if pilot else "backtest")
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


def run(workers=12, pilot=False):
    require_sealed_research_policy(CFG)
    P.mkdir(exist_ok=True)
    if not (P / "risk_manifest.json").exists():
        raise ValueError("Build risk cache first")
    if not pilot:
        fp = dict(
            config_sha256=sha(CONFIG),
            runner_sha256=sha(Path(__file__)),
            risk_manifest_sha256=sha(P / "risk_manifest.json"),
            holdout_accessed=False,
        )
        if (P / "protocol.json").exists():
            assert json.loads((P / "protocol.json").read_text()) == fp
        else:
            write_json(P / "protocol.json", fp)
    years = [2024] if pilot else CFG["folds"]
    for year in years:
        prepare(year)
    with ProcessPoolExecutor(
        max_workers=1 if pilot else 2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, [(year, workers, pilot) for year in years]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    run(a.workers, a.pilot)
