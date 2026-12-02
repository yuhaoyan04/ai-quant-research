"""Predeclared annual model rolls on one continuous 2020-2024 account.

No refitting, no holdout phase, no annual capital/position resets. Frozen v32
stock scores and v34 market forecasts are joined by signal date, not fill date.
"""

import argparse
from datetime import date
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import (
    checked_file,
    digest,
    freeze_plan,
    validate_training_segments,
    verify_cached_bundle,
)
from fit_rich_factor_study import write_json
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/framework_review_v35.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
P32 = ROOT / "data/processed/a_share_final_multifold_v32"
P33 = ROOT / "data/processed/a_share_market_allocation_v33"
P34 = ROOT / "data/processed/a_share_portfolio_execution_v34"


def load(path):
    return json.loads(Path(path).read_text())


def source_plan():
    files = [
        CONFIG,
        ROOT / "config/portfolio_execution_v34.yaml",
        Path(__file__),
        ROOT / "config/close5d_framework_transfer_repaired_v24.yaml",
        replay.CONFIG,
        replay.EXECUTION_CONFIG,
        ROOT / "config/research_access_policy.yaml",
        ROOT / "scripts/run_final_multifold.py",
        ROOT / "scripts/stage_close1d_research_replay.py",
        ROOT / "scripts/run_close1d_research_replay.py",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    files += [P34 / "risk_manifest.json", P32 / "inputs/manifest.json"]
    for year in CFG["folds"]:
        files += [
            P33 / f"fold_{year}/scores/manifest.json",
            P34 / f"fold_{year}/inputs/manifest.json",
            P32 / f"fold_{year}/controller/manifest.json",
        ]
        for model in CFG["models"]:
            files.append(P32 / f"fold_{year}/fit_cache/{model}.json")
    return {
        "protocol": CFG,
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))},
        "outcomes_accessed_at_registration": False,
        "historical_selection_disclosure": "2010-2024 already used in prior research; prospective plan applies only to this additional comparison, not the whole project.",
    }


def stage_continuous_inputs():
    score, control, inputs = P / "scores", P / "controller", P / "inputs"
    if (score / "manifest.json").exists():
        for root, entry in [
            (score, "scores"),
            (control, "exposure"),
            (inputs, "market_views"),
        ]:
            receipt = load(root / "manifest.json")
            checked_file(root / receipt[entry]["path"], receipt[entry]["sha256"])
        return
    tables, exposures, views, segments = [], [], [], []
    for year in CFG["folds"]:
        source = P33 / f"fold_{year}/scores"
        sm = load(source / "manifest.json")
        checked_file(source / sm["scores"]["path"], sm["scores"]["sha256"])
        table = pq.read_table(
            source / sm["scores"]["path"],
            filters=[
                ("trade_date", ">=", date(year, 1, 1)),
                ("trade_date", "<", date(year + 1, 1, 1)),
            ],
        )
        tables.append(table)
        parent = P32 / f"fold_{year}/controller"
        cm = load(parent / "manifest.json")
        checked_file(parent / cm["exposure"]["path"], cm["exposure"]["sha256"])
        exp = pd.read_parquet(parent / cm["exposure"]["path"])
        exposures.append(exp.loc[pd.to_datetime(exp.trade_date).dt.year.eq(year)])
        vm = load(P34 / f"fold_{year}/inputs/manifest.json")
        vp = P34 / f"fold_{year}/inputs" / vm["market_views"]["path"]
        checked_file(vp, vm["market_views"]["sha256"])
        view = pd.read_parquet(vp)
        views.append(view.loc[pd.to_datetime(view.trade_date).dt.year.eq(year)])
        segments.append(
            dict(
                signal_start=f"{year}-01-01",
                signal_end_exclusive=f"{year+1}-01-01",
                training_cutoff_exclusive=cm["training_cutoff_exclusive"],
                last_label_known=cm["last_label_known"],
                source_controller_sha256=digest(parent / "manifest.json"),
                source_scores_sha256=digest(source / "manifest.json"),
                source_market_views_sha256=digest(
                    P34 / f"fold_{year}/inputs/manifest.json"
                ),
            )
        )
    base = dict(
        holdout_accessed=False,
        research_end_exclusive="2025-01-01",
        training_cutoff_exclusive="2024-01-01",
        last_label_known=segments[-1]["last_label_known"],
        training_segments=segments,
    )
    for root in [score, control, inputs]:
        root.mkdir(parents=True, exist_ok=True)
    table = pa.concat_tables(tables)
    validate_training_segments(table["trade_date"].to_numpy(), base)
    pq.write_table(table, score / "scores.parquet", compression="zstd")
    write_json(
        score / "manifest.json",
        dict(
            **base,
            **{
                k: sm[k]
                for k in [
                    "minimum_listing_age_days",
                    "listing_notices_sha256",
                    "listing_age_source_sha256",
                ]
            },
            scores=dict(path="scores.parquet", sha256=digest(score / "scores.parquet")),
            strategies={
                f"v35_{m}{suffix}": m + suffix + "_score"
                for m in CFG["models"]
                for suffix in ["", "_raw"]
            },
        ),
    )
    pd.concat(exposures, ignore_index=True).to_parquet(
        control / "exposures.parquet", index=False
    )
    write_json(
        control / "manifest.json",
        dict(
            **base,
            exposure=dict(
                path="exposures.parquet", sha256=digest(control / "exposures.parquet")
            ),
        ),
    )
    view = pd.concat(views, ignore_index=True)
    validate_training_segments(view.trade_date, base)
    view.to_parquet(inputs / "market_views.parquet", index=False)
    rm = load(P34 / "risk_manifest.json")
    checked_file(P34 / "risk_inputs.npz", rm["cache_sha256"])
    write_json(
        inputs / "manifest.json",
        dict(
            **base,
            risk_cache=dict(
                path=str((P34 / "risk_inputs.npz").relative_to(ROOT)),
                sha256=rm["cache_sha256"],
            ),
            market_views=dict(
                path="market_views.parquet",
                sha256=digest(inputs / "market_views.parquet"),
            ),
        ),
    )


def design():
    c34 = yaml.safe_load((ROOT / "config/portfolio_execution_v34.yaml").read_text())
    ref = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    common = {
        **ref["base"],
        **ref["buffer_on"],
        "volatility_weight_power": 1,
        "exposure_mode": "external_ridge",
        "fee_scope": "child",
        "expire_window_orders": True,
        "execution_cash_mode": "window_start",
        "average_fill_price": True,
        "half_spread_tick_floor": 0.5,
    }
    policies, rows = {}, []
    for model in CFG["models"]:
        for allocation in CFG["allocations"]:
            for execution in CFG["execution_scenarios"]:
                name = f"v35_{model}__{allocation}_{execution}"
                policy = dict(
                    source=f"v35_{model}",
                    **common,
                    **c34["execution_scenarios"][execution],
                )
                if allocation != "reference":
                    policy.update(
                        weighting="joint_cash_qp",
                        weight_score_source=f"v35_{model}_raw",
                        output_transform="raw",
                        volatility_weight_power=0,
                        weight_band=0.0,
                        optimizer_risk_aversion=c34["optimizer"]["risk_aversion"],
                        qp_alpha_shrinkage=c34["optimizer"]["alpha_shrinkage"],
                        qp_market_shrinkage=c34["optimizer"]["market_shrinkage"],
                        optimizer_turnover_bps=c34["optimizer"][
                            (
                                "sticky_turnover_penalty_bps"
                                if allocation == "joint_sticky"
                                else "turnover_penalty_bps"
                            )
                        ],
                    )
                policies[name] = policy
                rows.append(
                    dict(
                        strategy=name,
                        model=model,
                        allocation=allocation,
                        execution=execution,
                    )
                )
    return policies, rows, ref


def run(workers=12):
    require_sealed_research_policy(CFG)
    P.mkdir(parents=True, exist_ok=True)
    freeze_plan(P / "registered_plan.json", source_plan())
    stage_continuous_inputs()
    stage_fold(2020, P / "market", P / "scores")
    verify_cached_bundle(P / "market", load(P / "market/manifest.json"))
    policies, rows, ref = design()
    (P / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).to_csv(P / "design.csv", index=False)
    settings = yaml.safe_load(replay.CONFIG.read_text())
    settings.update(first_mark=date(2020, 1, 2), fold="continuous_v35")
    (P / "replay.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    if (P / "runs/manifest.json").exists():
        verify_cached_bundle(P / "runs", load(P / "runs/manifest.json"))
        return
    print("Registered continuous-account cases", len(rows), flush=True)
    replay.run(
        P / "market",
        P / "runs",
        workers,
        ROOT / ref["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=P / "policies.yaml",
        external_exposure=P / "controller",
        replay_config=P / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=P / "inputs",
    )
    verify_cached_bundle(P / "runs", load(P / "runs/manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    run(parser.parse_args().workers)
