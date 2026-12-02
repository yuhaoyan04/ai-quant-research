"""Registered input/output transforms and statistical-risk portfolio controls."""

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
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
import yaml

from quant_research.advanced_preprocessing import (
    gaussian_from_rank,
    conditional_rank,
    fit_whitening,
    fit_return_calibration,
    apply_return_calibration,
)
from quant_research.close1d_baselines import daily_slices, training_targets
from quant_research.ingest import ROOT
from quant_research.model_ensemble import daily_rank
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from quant_research.research_review import (
    checked_file,
    digest,
    freeze_plan,
    verify_cached_bundle,
)
from quant_research.statistical_risk import pca_snapshot
from fit_rich_factor_study import write_json
from research_model_ensemble_v36 import outer_raw, common_mask
from research_framework_review_v35 import design as base_design
from research_review_platform_v35 import require_review_runtime
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/advanced_pipeline_v37.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
P32 = ROOT / "data/processed/a_share_final_multifold_v32"
P34 = ROOT / "data/processed/a_share_portfolio_execution_v34"
P35 = ROOT / "data/processed/a_share_framework_review_v35"
P36 = ROOT / "data/processed/a_share_model_ensemble_v36"
MODELS = {
    "ridge_gaussian": "gaussian",
    "ridge_whiten": "gaussian",
    "ridge_conditional": "conditional_gaussian",
    "xgb_conditional": "conditional_rank",
}


def load(path):
    return json.loads(Path(path).read_text())


def register():
    require_review_runtime()
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        ROOT / "config/final_multifold_v32.yaml",
        ROOT / "config/portfolio_execution_v34.yaml",
        ROOT / "config/close5d_framework_transfer_repaired_v24.yaml",
        ROOT / "config/research_access_policy.yaml",
        ROOT / "scripts/run_final_multifold.py",
        ROOT / "scripts/stage_close1d_research_replay.py",
        ROOT / "scripts/run_close1d_research_replay.py",
        ROOT / "scripts/research_framework_review_v35.py",
        ROOT / "scripts/research_model_ensemble_v36.py",
        replay.CONFIG,
        replay.EXECUTION_CONFIG,
        P32 / "inputs/manifest.json",
        P34 / "risk_manifest.json",
        P35 / "review.json",
        P36 / "audit.json",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    for year in CFG["folds"]:
        files += [
            P32 / f"fold_{year}/scores/manifest.json",
            P32 / f"fold_{year}/controller/manifest.json",
            P34 / f"fold_{year}/inputs/manifest.json",
        ]
        files += [
            P32 / f"fold_{year}/fit_cache/{name}.json"
            for name in ["xgb_final", "ridge"]
        ]
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(ROOT)): digest(f) for f in sorted(set(files))},
            new_comparison_outcomes_accessed_before_registration=False,
            historical_research_reused=True,
        ),
    )


def build_inputs():
    root = P / "inputs"
    if (root / "manifest.json").exists():
        verify_cached_bundle(root, load(root / "manifest.json"))
        return
    root.mkdir(parents=True, exist_ok=True)
    im = load(P32 / "inputs/manifest.json")
    for name in ["rankx.npy", "context.npz", "keys.parquet"]:
        checked_file(P32 / "inputs" / name, im["files"][name])
    ctx = np.load(P32 / "inputs/context.npz")
    dates = ctx["dates"]
    assert_research_dates(dates)
    x = np.load(P32 / "inputs/rankx.npy", mmap_mode="r")
    outputs = {
        name: np.lib.format.open_memmap(
            root / f"{name}.npy", mode="w+", dtype="float32", shape=x.shape
        )
        for name in ["gaussian", "conditional_rank", "conditional_gaussian"]
    }
    controls = [
        im["factor_columns"].index(name)
        for name in ["log_float_mcap", "amount_mean_20d"]
    ]
    for sl in daily_slices(dates):
        raw = np.asarray(x[sl], float)
        conditional = conditional_rank(raw, controls)
        outputs["gaussian"][sl] = gaussian_from_rank(raw)
        outputs["conditional_rank"][sl] = conditional
        outputs["conditional_gaussian"][sl] = gaussian_from_rank(conditional)
    for a in outputs.values():
        a.flush()
    write_json(
        root / "manifest.json",
        dict(
            holdout_accessed=False,
            rows=len(x),
            columns=im["factor_columns"],
            source_sha256=digest(P32 / "inputs/manifest.json"),
            files={f"{name}.npy": digest(root / f"{name}.npy") for name in outputs},
        ),
    )
    print("Advanced contemporaneous input matrices ready", x.shape, flush=True)


def build_risk():
    if (P / "statistical_risk_manifest.json").exists():
        m = load(P / "statistical_risk_manifest.json")
        checked_file(P / "statistical_risk.npz", m["sha256"])
        return
    root = ROOT / "data/processed/a_share_repaired_research_v24"
    m = load(root / "manifest.json")
    frames = []
    for year in range(2019, 2025):
        rel = f"daily/year={year}/data.parquet"
        checked_file(root / rel, m["partitions"][rel]["sha256"])
        frames.append(
            pq.ParquetFile(root / rel)
            .read(columns=["trade_date", "security_id", "qfq_return_1d"])
            .to_pandas()
        )
    f = pd.concat(frames, ignore_index=True)
    panel = f.pivot(
        index="trade_date", columns="security_id", values="qfq_return_1d"
    ).sort_index()
    raw = panel.to_numpy().clip(-0.3, 0.3)
    dates = pd.DatetimeIndex(panel.index)
    assert_research_dates(dates)
    end = np.r_[dates.to_period("M")[:-1] != dates.to_period("M")[1:], True]
    take = np.flatnonzero(end & (np.arange(len(dates)) >= CFG["risk"]["lookback"] - 1))
    bs = []
    ds = []
    counts = []
    with threadpool_limits(limits=12):
        for row in take:
            b, d, valid = pca_snapshot(
                raw[row - 119 : row + 1],
                components=CFG["risk"]["components"],
                low_rank_weight=CFG["risk"]["low_rank_weight"],
                minimum_history=CFG["risk"]["minimum_history"],
                diagonal_floor=CFG["risk"]["diagonal_floor"],
                fallback=CFG["risk"]["fallback_diagonal"],
            )
            bs.append(b)
            ds.append(d)
            counts.append(int(valid.sum()))
    np.savez_compressed(
        P / "statistical_risk.npz",
        dates=dates[take].to_numpy(dtype="datetime64[D]"),
        names=panel.columns.to_numpy(dtype=str),
        loadings=np.asarray(bs, dtype="float32"),
        diagonal=np.asarray(ds, dtype="float32"),
    )
    write_json(
        P / "statistical_risk_manifest.json",
        dict(
            holdout_accessed=False,
            sha256=digest(P / "statistical_risk.npz"),
            source_manifest_sha256=digest(root / "manifest.json"),
            fit_dates=dates[take].strftime("%Y-%m-%d").tolist(),
            valid_stock_counts=counts,
            settings=CFG["risk"],
            source_sha256=digest(ROOT / "src/quant_research/statistical_risk.py"),
        ),
    )
    print("Monthly causal PCA risk snapshots ready", len(take), flush=True)


def fit_model(task):
    year, name = task
    root = P / f"fold_{year}/fit/{name}"
    if (root / "manifest.json").exists():
        verify_cached_bundle(root, load(root / "manifest.json"))
        return
    root.mkdir(parents=True, exist_ok=True)
    ctx = np.load(P32 / "inputs/context.npz")
    im = load(P32 / "inputs/manifest.json")
    mask = common_mask(ctx, f"{year}-01-01")
    first = im["folds"][str(year)]["first"]
    x = np.load(P / "inputs" / f"{MODELS[name]}.npy", mmap_mode="r")
    dates = ctx["dates"][mask]
    target = training_targets(ctx["y5"][mask], dates, "demeaned")
    _, inv, count = np.unique(dates, return_inverse=True, return_counts=True)
    weight = len(dates) / (len(count) * count[inv])
    train = x[mask].astype(float)
    test = x[first:].astype(float)
    fitted_transform = None
    if name == "ridge_whiten":
        mean, transform = fit_whitening(
            train,
            dates,
            ctx["known5"][mask],
            f"{year}-01-01",
            CFG["input"]["covariance_shrinkage"],
        )
        train = (train - mean) @ transform
        test = (test - mean) @ transform
        np.savez(root / "whitening.npz", mean=mean, transform=transform)
        fitted_transform = dict(
            last_label_known=str(ctx["known5"][mask].max()),
            training_rows=int(mask.sum()),
        )
    params = yaml.safe_load((ROOT / "config/final_multifold_v32.yaml").read_text())[
        "final_model"
    ]
    model = (
        XGBRegressor(**params, objective="reg:squarederror", n_jobs=12)
        if name.startswith("xgb")
        else Ridge(alpha=0.01 * weight.sum())
    )
    with threadpool_limits(limits=12), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train, target, sample_weight=weight)
        pred = model.predict(test).astype(float)
    if caught or not np.isfinite(pred).all():
        raise ValueError(
            f"Advanced fit warning/nonfinite prediction: {year}/{name}: {caught}"
        )
    np.save(root / "predictions.npy", pred)
    joblib.dump(model, root / "model.joblib")
    write_json(
        root / "manifest.json",
        dict(
            holdout_accessed=False,
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=str(ctx["known5"][mask].max()),
            training_rows=int(mask.sum()),
            parameters=model.get_params(),
            whitening=fitted_transform,
            input_manifest_sha256=digest(P / "inputs/manifest.json"),
            files={p.name: digest(p) for p in root.iterdir() if p.is_file()},
        ),
    )
    print("Advanced model fit", year, name, flush=True)


def fit_calibration(year, model, ctx, xrisk):
    root = P / f"fold_{year}/calibration"
    path = root / f"{model}.json"
    if path.exists():
        return load(path)
    rows = []
    raw = []
    q = []
    sources = {}
    for inner in range(2016, year):
        if inner < 2020:
            source = P36 / f"oof/year_{inner}"
            m = load(source / "manifest.json")
            verify_cached_bundle(source, m)
            a = np.load(source / "predictions.npz")
            ix = a["rows"]
            pred = a[model]
            if m["last_label_known"] >= f"{inner}-01-01":
                raise ValueError("Immature OOF calibration base model")
            sources[str(source.relative_to(ROOT))] = digest(source / "manifest.json")
        else:
            first, a = outer_raw(inner, [model])
            ix = np.flatnonzero(
                (ctx["dates"] >= np.datetime64(f"{inner}-01-01"))
                & (ctx["dates"] < np.datetime64(f"{inner+1}-01-01"))
            )
            pred = a[model][ix - first]
            sources[f"v32/fold_{inner}"] = digest(
                P32 / f"fold_{inner}/fit_cache/{model}.json"
            )
        d = ctx["dates"][ix]
        score = daily_rank(pred, d) + 0.65 * xrisk[ix]
        rows.append(ix)
        raw.append(pred)
        q.append((daily_rank(score, d) + 1) / 2)
    ix = np.concatenate(rows)
    target = ctx["y5"][ix].copy()
    target[~common_mask(ctx, f"{year}-01-01")[ix]] = np.nan
    curve = fit_return_calibration(
        np.concatenate(raw),
        np.concatenate(q),
        target,
        ctx["dates"][ix],
        ctx["known5"][ix],
        f"{year}-01-01",
        bins=CFG["output_calibration"]["bins"],
        prior_days=CFG["output_calibration"]["prior_days"],
        bounds=tuple(CFG["output_calibration"]["scale_bounds"]),
    )
    root.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(**curve, oof_sources=sources, holdout_accessed=False))
    return load(path)


def prepare_fold(year):
    root = P / f"fold_{year}/scores"
    if (root / "manifest.json").exists():
        verify_cached_bundle(root, load(root / "manifest.json"))
        return
    im = load(P32 / "inputs/manifest.json")
    ctx = np.load(P32 / "inputs/context.npz")
    x = np.load(P32 / "inputs/rankx.npy", mmap_mode="r")
    cols = [
        im["factor_columns"].index(n)
        for n in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    xrisk = -x[:, cols].mean(axis=1)
    first, anchors = outer_raw(year, ["xgb_final", "ridge"])
    dates = ctx["dates"][first:]
    raw = dict(xgb=anchors["xgb_final"], ridge=anchors["ridge"])
    for name in MODELS:
        r = P / f"fold_{year}/fit/{name}"
        verify_cached_bundle(r, load(r / "manifest.json"))
        raw[name] = np.load(r / "predictions.npy")
    table = pq.ParquetFile(P32 / "inputs/keys.parquet").read().slice(first)
    scores = {
        name: daily_rank(values, dates) + 0.65 * xrisk[first:]
        for name, values in raw.items()
    }
    for base, model, modes in [
        ("xgb", "xgb_final", ["scale", "curve"]),
        ("ridge", "ridge", ["curve"]),
    ]:
        calibration = fit_calibration(year, model, ctx, xrisk)
        q = (daily_rank(scores[base], dates) + 1) / 2
        for mode in modes:
            name = f"{base}_{mode}"
            values = np.empty(len(dates))
            for sl in daily_slices(dates):
                values[sl] = apply_return_calibration(
                    raw[base][sl], q[sl], calibration, mode
                )
            raw[name] = values
            scores[name] = scores[base]
    for name in CFG["sources"]:
        table = table.append_column(
            name + "_score", pa.array(scores[name])
        ).append_column(name + "_raw_score", pa.array(raw[name]))
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, root / "scores.parquet", compression="zstd")
    mask = common_mask(ctx, f"{year}-01-01")
    write_json(
        root / "manifest.json",
        dict(
            **im["meta"],
            holdout_accessed=False,
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=str(ctx["known5"][mask].max()),
            strategies={
                f"v37_{n}{suffix}": n + suffix + "_score"
                for n in CFG["sources"]
                for suffix in ["", "_raw"]
            },
            scores=dict(path="scores.parquet", sha256=digest(root / "scores.parquet")),
            files={"scores.parquet": digest(root / "scores.parquet")},
            calibration_files={
                p.name: digest(p) for p in (root.parent / "calibration").glob("*.json")
            },
        ),
    )
    print("Advanced fold score channels prepared", year, flush=True)


def prepare_continuous():
    root = P / "continuous/scores"
    if (root / "manifest.json").exists():
        verify_cached_bundle(root, load(root / "manifest.json"))
        return
    tables = []
    segments = []
    for year in CFG["folds"]:
        source = P / f"fold_{year}/scores"
        m = load(source / "manifest.json")
        verify_cached_bundle(source, m)
        tables.append(
            pq.read_table(
                source / "scores.parquet",
                filters=[
                    ("trade_date", ">=", date(year, 1, 1)),
                    ("trade_date", "<", date(year + 1, 1, 1)),
                ],
            )
        )
        segments.append(
            dict(
                signal_start=f"{year}-01-01",
                signal_end_exclusive=f"{year+1}-01-01",
                training_cutoff_exclusive=f"{year}-01-01",
                last_label_known=m["last_label_known"],
                source_sha256=digest(source / "manifest.json"),
            )
        )
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.concat_tables(tables), root / "scores.parquet", compression="zstd"
    )
    m.update(
        scores=dict(path="scores.parquet", sha256=digest(root / "scores.parquet")),
        files={"scores.parquet": digest(root / "scores.parquet")},
        training_segments=segments,
    )
    write_json(root / "manifest.json", m)


def design(continuous):
    templates, _, _ = base_design()
    policies = {}
    profiles = {}
    rows = []
    combinations = [("legacy", "volume_impact"), ("pca10", "volume_impact")]
    if continuous:
        combinations += [("pca08", "volume_impact"), ("pca10", "cautious")]
    for source in CFG["sources"]:
        choices = list(combinations)
        if source == "xgb":
            choices += [("pca_only", "volume_impact"), ("legacy10", "volume_impact")]
        for profile, execution in choices:
            name = f"v37_{source}__{profile}_{execution}"
            p = dict(templates[f"v35_xgb_final__joint_cash_{execution}"])
            p.update(source=f"v37_{source}", weight_score_source=f"v37_{source}_raw")
            policies[name] = p
            profiles[name] = dict(
                risk_mode="legacy" if profile.startswith("legacy") else "pca",
                vol_target=(
                    0.08
                    if profile == "pca08"
                    else 0.10 if profile in ["pca10", "legacy10"] else None
                ),
            )
            rows.append(
                dict(
                    strategy=name, model=source, allocation=profile, execution=execution
                )
            )
    return policies, profiles, rows


def replay_one(task):
    year, workers = task
    continuous = year is None
    root = P / ("continuous" if continuous else f"fold_{year}")
    out = root / "backtest"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    stage_fold(2020 if continuous else year, root / "market", root / "scores")
    policies, profiles, rows = design(continuous)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).to_csv(out / "design.csv", index=False)
    write_json(
        out / "allocator.json",
        dict(
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            risk=dict(
                path=str((P / "statistical_risk.npz").relative_to(ROOT)),
                sha256=digest(P / "statistical_risk.npz"),
            ),
            profiles=profiles,
        ),
    )
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(
        first_mark=date.fromisoformat(
            load(root / "market/manifest.json")["first_session"]
        ),
        fold="advanced_continuous" if continuous else str(year),
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    reference = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Advanced replay", year, "cases", len(rows), flush=True)
    replay.run(
        root / "market",
        out / "runs",
        workers,
        ROOT / reference["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=(
            P35 / "controller" if continuous else P32 / f"fold_{year}/controller"
        ),
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=P35 / "inputs" if continuous else P34 / f"fold_{year}/inputs",
        allocation_bundle=out / "allocator.json",
    )


def run(workers=12):
    register()
    build_inputs()
    build_risk()
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(
            pool.map(
                fit_model, [(year, name) for year in CFG["folds"] for name in MODELS]
            )
        )
    for year in CFG["folds"]:
        prepare_fold(year)
    prepare_continuous()
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(replay_one, [(year, workers) for year in CFG["folds"]]))
    replay_one((None, workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    run(p.parse_args().workers)
