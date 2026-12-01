"""Matched return-vector ablation; reuse the identical QP and execution path."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import shutil
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.experiment_registry import sha256_file as sha
from fit_rich_factor_study import write_json
import research_portfolio_execution_v34 as study
import analyze_execution_operations as operations
from analyze_portfolio_execution_v34 import extra_case

PRIMARY = study.P
OUT = PRIMARY / "ablation"
CONFIG = ROOT / "config/portfolio_v34_ablation.yaml"


def design(year):
    rows = []
    for model in study.CFG["models"]:
        for label in ["alpha_only", "market_only"]:
            rows.append(
                dict(
                    model=model,
                    allocation=label,
                    execution="volume_impact",
                    strategy=f"v34a_{year}_{model}__{label}",
                    source=f"v33_{year}_{model}",
                    settings=dict(
                        weighting="joint_cash_qp",
                        weight_score_source=f"v33_{year}_{model}_raw",
                        output_transform="raw",
                        volatility_weight_power=0,
                        weight_band=0,
                        optimizer_risk_aversion=4.0,
                        optimizer_turnover_bps=15.0,
                        volatility_impact_coefficient=0.5,
                        touched_limit_capacity_fraction=1.0,
                        qp_alpha_shrinkage=0.0 if label == "market_only" else 0.25,
                        qp_market_shrinkage=0.0 if label == "alpha_only" else 0.5,
                    ),
                )
            )
    return rows


def one(year):
    return study.one((year, 4, False))


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    OUT.mkdir(exist_ok=True)
    for y in cfg["folds"]:
        root = OUT / f"fold_{y}"
        root.mkdir(exist_ok=True)
        if not (root / "inputs").exists():
            shutil.copytree(PRIMARY / f"fold_{y}/inputs", root / "inputs")
    study.P = OUT
    study.design = design
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, cfg["folds"]))
    frames = []
    audits = []
    extra = []
    for y in cfg["folds"]:
        root = OUT / f"fold_{y}/backtest"
        m = json.loads((root / "runs/manifest.json").read_text())
        d = pd.read_csv(root / "design.csv")
        t = pd.read_csv(root / "runs/summary.csv").merge(
            d, on="strategy", validate="one_to_one"
        )
        t["fold"] = y
        frames.append(t)
        operations.P = root
        operations.POLICIES = m["portfolios"]
        operations.SPREAD_STUDY = False
        rows = [
            {**r, "variant": "ablation", "expected_sessions": m["sessions"]}
            for r in t.to_dict("records")
        ]
        for r in rows:
            audits.append(operations.audit_case(r))
            extra.append(extra_case((root, {**r, "allocation": "joint_cash"})))
    pd.concat(frames, ignore_index=True).merge(
        pd.DataFrame(extra), on="strategy", validate="one_to_one"
    ).to_csv(OUT / "all_results.csv", index=False)
    write_json(
        OUT / "audit.json",
        dict(
            holdout_accessed=False,
            cases=20,
            orders=sum(r["orders"] for r in audits),
            fills=sum(r["fills"] for r in audits),
            config_sha256=sha(CONFIG),
            qualified_as_return_vector_ablation=True,
        ),
    )


if __name__ == "__main__":
    run()
