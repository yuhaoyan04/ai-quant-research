"""Structural covariance repair with separate artifacts and fixed controls."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import multiprocessing
from pathlib import Path
import os
import shutil
import numpy as np
import pandas as pd
import yaml

from quant_research.ingest import ROOT
from quant_research.research_review import (
    digest,
    freeze_plan,
    verify_cached_bundle,
    checked_file,
)
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json
from research_advanced_pipeline_v37 import P as PARENT, load, design
from stage_close1d_research_replay import screened_score_targets
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/advanced_common_risk_v37.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]


def build_risk():
    if (P / "risk_manifest.json").exists():
        checked_file(P / "risk.npz", load(P / "risk_manifest.json")["sha256"])
        return
    a = np.load(PARENT / "statistical_risk.npz")
    b = a["loadings"].astype(float)
    d = a["diagonal"].astype(float)
    before = (b * b).sum(axis=2) + d
    added = b[:, :, 0] ** 2
    b[:, :, 0] *= np.sqrt(2)
    d = np.maximum(d - added, 0.0001)
    after = (b * b).sum(axis=2) + d
    if not np.isfinite(b).all() or not (d > 0).all() or (after < before - 1e-12).any():
        raise ValueError("Risk repair changed variance incorrectly")
    np.savez_compressed(
        P / "risk.npz",
        dates=a["dates"],
        names=a["names"],
        loadings=b.astype("float32"),
        diagonal=d.astype("float32"),
    )
    write_json(
        P / "risk_manifest.json",
        dict(
            holdout_accessed=False,
            sha256=digest(P / "risk.npz"),
            source_sha256=digest(PARENT / "statistical_risk.npz"),
            method="Restore leading loading by sqrt(2), offset diagonal where possible; no additional observations or fitted scale.",
            minimum_diagonal=float(d.min()),
            maximum_floor_variance_increase=float((after - before).max()),
        ),
    )


def one(year):
    continuous = year is None
    source = PARENT / ("continuous" if continuous else f"fold_{year}")
    root = P / ("continuous" if continuous else f"fold_{year}")
    out = root / "backtest"
    market = root / "market"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    if not (market / "manifest.json").exists():
        import stage_close1d_research_replay as stage

        pm = load(source / "market/manifest.json")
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
        target = market / "market.parquet"
        if not target.exists():
            try:
                os.link(source / "market/market.parquet", target)
            except OSError:
                shutil.copyfile(source / "market/market.parquet", target)
        receipt = {
            **pm,
            **extra,
            "score_hashes": hashes,
            "target_rows": len(scores),
            "builder_sha256": digest(Path(__file__)),
            "files": {
                name: digest(market / name)
                for name in ["targets.parquet", "market.parquet"]
            },
        }
        write_json(market / "manifest.json", receipt)
    policies, profiles, rows = design(continuous)
    rows = [
        r
        for r in rows
        if r["model"] in CFG["sources"]
        and r["allocation"] in ["pca_only", "pca10"]
        and (
            r["execution"] == "volume_impact"
            or continuous
            and r["model"] == "xgb_curve"
            and r["allocation"] == "pca10"
        )
    ]
    # Parent contains PCA-only for XGB; add the same declared control for other sources.
    for model in CFG["sources"]:
        if model != "xgb":
            key = f"v37_{model}__pca10_volume_impact"
            name = f"v37_{model}__pca_only_volume_impact"
            rows.append(
                dict(
                    strategy=name,
                    model=model,
                    allocation="pca_only",
                    execution="volume_impact",
                )
            )
            policies[name] = dict(policies[key])
            profiles[name] = dict(risk_mode="pca", vol_target=None)
    chosen = {r["strategy"] for r in rows}
    policies = {
        k: {
            **v,
            "qp_alpha_shrinkage": CFG["alpha_coefficients"][
                next(r["model"] for r in rows if r["strategy"] == k)
            ],
        }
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
                path=str((P / "risk.npz").relative_to(ROOT)),
                sha256=digest(P / "risk.npz"),
            ),
            profiles=profiles,
        ),
    )
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(
        first_mark=date.fromisoformat(load(market / "manifest.json")["first_session"]),
        fold="risk_repair" if continuous else str(year),
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    ref = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Common-risk repair replay", year, "cases", len(rows), flush=True)
    replay.run(
        market,
        out / "runs",
        6,
        ROOT / ref["execution"]["listing_notices"],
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
        PARENT / "risk_forecast_calibration_notes.json",
        PARENT / "statistical_risk_manifest.json",
    ]
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(p.relative_to(ROOT)): digest(p) for p in files},
            follows_initial_diagnostics=True,
        ),
    )
    build_risk()
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, CFG["folds"]))
    one(None)


if __name__ == "__main__":
    run()
