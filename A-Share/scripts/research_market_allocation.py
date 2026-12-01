"""Isolate market timing and bounded stock-score allocation in five purged folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import multiprocessing
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge, HuberRegressor
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.multifold_protocol import matured_mask
from quant_research.market_allocation import quartile_exposure, causal_smoothing
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay
import analyze_execution_operations as operations

CONFIG = ROOT / "config/market_allocation_v33.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
PARENT = ROOT / CFG["parent"]


def market_fit(frame, target, known, cutoff, kind):
    mask = matured_mask(
        frame.index.to_numpy(), known.to_numpy(), target.to_numpy(), cutoff
    )
    assert mask.sum() > 500 and pd.Timestamp(known.loc[mask].max()) < pd.Timestamp(
        cutoff
    )
    med = frame.loc[mask].median().fillna(0)
    filled = frame.fillna(med)
    mean = filled.loc[mask].mean()
    std = filled.loc[mask].std(ddof=0).replace(0, 1)
    x = ((filled - mean) / std).clip(-8, 8).to_numpy()
    model = (
        Ridge(alpha=0.01 * mask.sum())
        if kind == "ridge"
        else HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=1000, tol=1e-8)
    )
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
        warnings.simplefilter("always")
        model.fit(x[mask], target.loc[mask])
    assert not caught, [str(w.message) for w in caught]
    return (
        model.predict(x),
        dict(
            cutoff=cutoff,
            kind=kind,
            rows=int(mask.sum()),
            last_signal=str(frame.index[mask].max().date()),
            last_label_known=str(known.loc[mask].max().date()),
        ),
        dict(model=model, medians=med, means=mean, scales=std),
    )


def prepare_fold(year):
    root = P / f"fold_{year}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "controller/manifest.json").exists() and (
        root / "scores/manifest.json"
    ).exists():
        return
    parent = PARENT / f"fold_{year}"
    im = json.loads((PARENT / "inputs/manifest.json").read_text())
    sm = json.loads((parent / "scores/manifest.json").read_text())
    first = im["folds"][str(year)]["first"]
    score_root = root / "scores"
    score_root.mkdir(exist_ok=True)
    if not (score_root / "manifest.json").exists():
        path = parent / "scores" / sm["scores"]["path"]
        assert sha(path) == sm["scores"]["sha256"]
        table = pq.ParquetFile(path).read(
            columns=[
                "security_id",
                "trade_date",
                "instrument_id",
                "available_date",
                *[n + "_score" for n in CFG["models"]],
            ]
        )
        for name in CFG["models"]:
            path = parent / f"fit_cache/{name}.npz"
            receipt = json.loads(path.with_suffix(".json").read_text())
            assert sha(path) == receipt["sha256"]
            raw = np.load(path)[name]
            assert len(raw) == len(table)
            table = table.append_column(name + "_raw_score", pa.array(raw))
        pq.write_table(table, score_root / "scores.parquet", compression="zstd")
        write_json(
            score_root / "manifest.json",
            dict(
                **{
                    k: sm[k]
                    for k in [
                        "minimum_listing_age_days",
                        "listing_notices_sha256",
                        "listing_age_source_sha256",
                    ]
                },
                holdout_accessed=False,
                scores=dict(
                    path="scores.parquet", sha256=sha(score_root / "scores.parquet")
                ),
                strategies={
                    f"v33_{year}_{n}{suffix}": n + suffix + "_score"
                    for n in CFG["models"]
                    for suffix in ["", "_raw"]
                },
                stock_models_unchanged=True,
                parent_score_sha256=sha(parent / "scores/manifest.json"),
            ),
        )
    context_root = ROOT / "data/processed/a_share_market_exposure_scores_repaired_v24"
    cm = json.loads((context_root / "manifest.json").read_text())
    audit = json.loads((context_root / "reconstruction_audit.json").read_text())
    assert sha(context_root / "audit_context.parquet") == audit["context_sha256"]
    frame = pd.read_parquet(context_root / "audit_context.parquet")[
        cm["context_columns"]
    ]
    frame.index = pd.to_datetime(frame.index)
    ctx = np.load(PARENT / "inputs/context.npz")
    valid = np.isfinite(ctx["y5"]) & ~np.isnat(ctx["known5"])
    labels = pd.DataFrame(
        dict(
            day=pd.to_datetime(ctx["dates"][valid]),
            y=ctx["y5"][valid],
            known=pd.to_datetime(ctx["known5"][valid]),
        )
    )
    target = labels.groupby("day").y.mean().reindex(frame.index)
    known = labels.groupby("day").known.max().reindex(frame.index)
    cutoff = f"{year}-01-01"
    test = frame.index >= pd.Timestamp(cutoff)
    outer = matured_mask(
        frame.index.to_numpy(), known.to_numpy(), target.to_numpy(), cutoff
    )
    train_audits = []
    calibration = {}
    paths = {}
    for kind in ["ridge", "huber"]:
        pred, trace, model = market_fit(frame, target, known, cutoff, kind)
        train_audits.append(trace)
        oof = np.full(len(frame), np.nan)
        for inner_year in range(year - CFG["oof_years"], year):
            ip, trace, _ = market_fit(frame, target, known, f"{inner_year}-01-01", kind)
            train_audits.append(trace)
            use = (frame.index.year == inner_year) & outer
            oof[use] = ip[use]
        calibration_mask = np.isfinite(oof) & outer
        assert calibration_mask.sum() > 800
        values = oof[calibration_mask]
        calibration[kind] = dict(
            q25=float(np.quantile(values, 0.25)),
            q75=float(np.quantile(values, 0.75)),
            oof_days=int(calibration_mask.sum()),
            oof_correlation=float(
                spearmanr(
                    values, target.iloc[np.flatnonzero(calibration_mask)]
                ).statistic
            ),
            first_date=str(frame.index[calibration_mask].min().date()),
            last_label_known=str(known.loc[calibration_mask].max().date()),
        )
        exposure = quartile_exposure(pred[test], values)
        paths["external_oof" if kind == "ridge" else "external_huber_oof"] = exposure
        seed = float(quartile_exposure(values, values).mean())
        if kind == "ridge":
            paths["external_oof_smooth"] = causal_smoothing(
                exposure, seed, CFG["exposure_smoothing_span"]
            )
        joblib.dump(model, root / f"{kind}_market.joblib")
        pd.DataFrame(
            dict(
                trade_date=frame.index[calibration_mask],
                prediction=values,
                target=target.loc[calibration_mask].to_numpy(),
                known=known.loc[calibration_mask].to_numpy(),
            )
        ).to_parquet(root / f"{kind}_oof.parquet", index=False)
    baseline = pd.read_parquet(parent / "controller/exposures.parquet").set_index(
        "trade_date"
    )
    baseline.index = pd.to_datetime(baseline.index)
    assert baseline.index.equals(frame.index[test])
    paths["external_ridge"] = baseline.external_ridge.to_numpy()
    old = json.loads((parent / "controller/manifest.json").read_text())
    paths["external_ridge_smooth"] = causal_smoothing(
        paths["external_ridge"],
        old["constant_exposure"],
        CFG["exposure_smoothing_span"],
    )
    table = pd.DataFrame({"trade_date": frame.index[test], **paths})
    controller = root / "controller"
    controller.mkdir(exist_ok=True)
    table.to_parquet(controller / "exposures.parquet", index=False)
    write_json(
        controller / "manifest.json",
        dict(
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            training_cutoff_exclusive=cutoff,
            last_label_known=str(known.loc[outer].max().date()),
            exposure=dict(
                path="exposures.parquet", sha256=sha(controller / "exposures.parquet")
            ),
            inner_training_audits=train_audits,
            calibration=calibration,
            parent_controller_sha256=sha(parent / "controller/manifest.json"),
            parent_input_sha256=sha(PARENT / "inputs/manifest.json"),
            context_sha256=sha(context_root / "audit_context.parquet"),
        ),
    )
    print("Prepared market/weights fold", year, calibration, flush=True)


def design(year):
    variants = {
        "reference": {},
        "ridge_smooth": {"exposure_mode": "external_ridge_smooth"},
        "ridge_oof": {"exposure_mode": "external_oof"},
        "ridge_oof_smooth": {"exposure_mode": "external_oof_smooth"},
        "huber_oof": {"exposure_mode": "external_huber_oof"},
        "rank_tilt": {"weighting": "rank_alpha_tilt", "output_transform": "raw"},
        "zscore_tilt": {"weighting": "zscore_alpha_tilt", "output_transform": "raw"},
        "oof_smooth_rank_tilt": {
            "exposure_mode": "external_oof_smooth",
            "weighting": "rank_alpha_tilt",
            "output_transform": "raw",
        },
    }
    return [
        dict(
            model=m,
            variant=v,
            strategy=f"v33_{year}_{m}__{v}",
            source=f"v33_{year}_{m}",
            settings={
                **s,
                **(
                    {"weight_score_source": f"v33_{year}_{m}_raw"}
                    if "weighting" in s
                    else {}
                ),
            },
        )
        for m in CFG["models"]
        for v, s in variants.items()
    ]


def replay_fold(task):
    year, workers = task
    root = P / f"fold_{year}"
    out = root / "backtest"
    if (out / "runs/manifest.json").exists():
        return
    stage_fold(year, out / "market", root / "scores")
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
    policies = {
        r["strategy"]: {"source": r["source"], **common, **r["settings"]} for r in rows
    }
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).drop(columns="settings").to_csv(out / "design.csv", index=False)
    receipt = json.loads((out / "market/manifest.json").read_text())
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(
        first_mark=date.fromisoformat(receipt["first_session"]), fold=str(year)
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Replay market/weights fold", year, flush=True)
    replay.run(
        out / "market",
        out / "runs",
        workers,
        ROOT / ref["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=root / "controller",
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
    )


def audit_results():
    tables = []
    audits = []
    for y in CFG["folds"]:
        root = P / f"fold_{y}/backtest"
        receipt = json.loads((root / "runs/manifest.json").read_text())
        t = pd.read_csv(root / "runs/summary.csv").merge(
            pd.read_csv(root / "design.csv"), on="strategy", validate="one_to_one"
        )
        t["fold"] = y
        tables.append(t)
        operations.P = root
        operations.POLICIES = receipt["portfolios"]
        operations.SPREAD_STUDY = False
        rows = [
            {**r, "expected_sessions": receipt["sessions"]}
            for r in t.to_dict("records")
        ]
        with ProcessPoolExecutor(
            max_workers=8, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            audits += list(pool.map(operations.audit_case, rows))
        for m in CFG["models"]:
            old = PARENT / f"fold_{y}/backtest/runs" / f"v32_{y}_{m}__framework"
            new = root / "runs" / f"v33_{y}_{m}__reference"
            for name in ["nav", "positions", "orders", "fills", "sleeves"]:
                a = pd.read_parquet(old / f"{name}.parquet")
                b = pd.read_parquet(new / f"{name}.parquet")
                columns = [n for n in a if n != "strategy"]
                pd.testing.assert_frame_equal(a[columns], b[columns], check_exact=True)
        print("Audited and reference invariance passed", y, flush=True)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(P / "all_results.csv", index=False)
    result.groupby(["model", "variant"])[
        [
            "sharpe",
            "cagr",
            "calmar",
            "max_drawdown",
            "annual_gross_turnover",
            "mean_cash_weight",
            "mean_holdings",
        ]
    ].agg(["median", "min", "max"]).to_csv(P / "summary.csv")
    pairs = []
    for model in CFG["models"]:
        b = result.query('model==@model and variant=="reference"').set_index("fold")
        for variant, g in result.loc[result.model.eq(model)].groupby("variant"):
            d = g.set_index("fold").sharpe - b.sharpe
            pairs.append(
                dict(
                    model=model,
                    variant=variant,
                    median_delta=float(d.median()),
                    min_delta=float(d.min()),
                    max_delta=float(d.max()),
                    better_folds=int((d > 0).sum()),
                )
            )
    pd.DataFrame(pairs).to_csv(P / "paired.csv", index=False)
    pd.DataFrame(audits).to_csv(P / "execution_audit.csv", index=False)
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            replays=len(result),
            reference_ledger_invariance=True,
            orders=sum(a["orders"] for a in audits),
            fills=sum(a["fills"] for a in audits),
            overlapping_folds_are_not_independent=True,
        ),
    )


def run(workers=12):
    require_sealed_research_policy(CFG)
    P.mkdir(exist_ok=True)
    fingerprint = dict(
        config_sha256=sha(CONFIG),
        runner_sha256=sha(Path(__file__)),
        holdout_accessed=False,
    )
    if (P / "protocol.json").exists():
        old = json.loads((P / "protocol.json").read_text())
        if old["config_sha256"] != fingerprint["config_sha256"]:
            raise ValueError(
                "Changed settings require a new output version, not reuse of cached controllers"
            )
    else:
        write_json(P / "protocol.json", fingerprint)
    for y in CFG["folds"]:
        prepare_fold(y)
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(replay_fold, [(y, workers) for y in CFG["folds"]]))
    audit_results()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--phase", choices=["all", "prepare", "audit"], default="all")
    a = p.parse_args()
    if a.phase == "all":
        run(a.workers)
    elif a.phase == "audit":
        audit_results()
    else:
        P.mkdir(exist_ok=True)
        for y in CFG["folds"]:
            prepare_fold(y)
