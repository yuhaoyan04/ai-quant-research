"""Replace the conditional market-return forecast by a training-only constant."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import shutil
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.multifold_protocol import matured_mask
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.experiment_registry import sha256_file as sha
from fit_rich_factor_study import write_json
import research_portfolio_execution_v34 as study
import analyze_execution_operations as operations
from analyze_portfolio_execution_v34 import extra_case

PRIMARY = study.P
OUT = PRIMARY / "constant_market"
CONFIG = ROOT / "config/portfolio_v34_constant_market.yaml"


def design(year):
    return [
        dict(
            model=model,
            allocation="constant_market",
            execution="volume_impact",
            strategy=f"v34c_{year}_{model}__constant_market",
            source=f"v33_{year}_{model}",
            settings=dict(
                weighting="joint_cash_qp",
                weight_score_source=f"v33_{year}_{model}_raw",
                output_transform="raw",
                volatility_weight_power=0,
                weight_band=0.0,
                optimizer_risk_aversion=4.0,
                optimizer_turnover_bps=15.0,
                volatility_impact_coefficient=0.5,
                touched_limit_capacity_fraction=1.0,
            ),
        )
        for model in study.CFG["models"]
    ]


def one(year):
    return study.one((year, 2, False))


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    OUT.mkdir(exist_ok=True)
    ctx = np.load(study.PARENT / "inputs/context.npz")
    for year in cfg["folds"]:
        root = OUT / f"fold_{year}"
        root.mkdir(exist_ok=True)
        dest = root / "inputs"
        if not dest.exists():
            shutil.copytree(PRIMARY / f"fold_{year}/inputs", dest)
            use = matured_mask(ctx["dates"], ctx["known5"], ctx["y5"], f"{year}-01-01")
            mean = float(
                pd.Series(ctx["y5"][use], index=ctx["dates"][use])
                .groupby(level=0)
                .mean()
                .mean()
            )
            f = pd.read_parquet(dest / "market_views.parquet")
            f.market_mean5d = mean
            f.to_parquet(dest / "market_views.parquet", index=False)
            meta = json.loads((dest / "manifest.json").read_text())
            meta["market_views"]["sha256"] = sha(dest / "market_views.parquet")
            meta["market_view_type"] = "matured training-day mean"
            meta["market_prior"] = mean
            meta["last_label_known"] = str(ctx["known5"][use].max())
            meta["training_label_source_sha256"] = sha(
                study.PARENT / "inputs/manifest.json"
            )
            write_json(dest / "manifest.json", meta)
    study.P = OUT
    study.design = design
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, cfg["folds"]))
    frames = []
    audits = []
    extra = []
    for year in cfg["folds"]:
        root = OUT / f"fold_{year}/backtest"
        m = json.loads((root / "runs/manifest.json").read_text())
        t = pd.read_csv(root / "runs/summary.csv").merge(
            pd.read_csv(root / "design.csv"), on="strategy", validate="one_to_one"
        )
        t["fold"] = year
        frames.append(t)
        operations.P = root
        operations.POLICIES = m["portfolios"]
        operations.SPREAD_STUDY = False
        for row in t.to_dict("records"):
            audits.append(
                operations.audit_case(
                    {
                        **row,
                        "variant": "constant_market",
                        "expected_sessions": m["sessions"],
                    }
                )
            )
            extra.append(extra_case((root, {**row, "allocation": "joint_cash"})))
    pd.concat(frames, ignore_index=True).merge(
        pd.DataFrame(extra), on="strategy", validate="one_to_one"
    ).to_csv(OUT / "all_results.csv", index=False)
    write_json(
        OUT / "audit.json",
        dict(
            holdout_accessed=False,
            cases=10,
            orders=sum(r["orders"] for r in audits),
            fills=sum(r["fills"] for r in audits),
            config_sha256=sha(CONFIG),
            time_varying_market_mean_removed=True,
        ),
    )


if __name__ == "__main__":
    run()
