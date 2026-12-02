"""Purged OOF mixing and matched ensemble replays; sealed 2025/2026 untouched."""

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

from quant_research.close1d_baselines import training_targets
from quant_research.ingest import ROOT
from quant_research.model_ensemble import mix_predictions, fit_oof_pair
from quant_research.multifold_protocol import matured_mask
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
from fit_rich_factor_study import write_json
from research_framework_review_v35 import design as old_design
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/model_ensemble_v36.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
P32 = ROOT / "data/processed/a_share_final_multifold_v32"
P34 = ROOT / "data/processed/a_share_portfolio_execution_v34"
P35 = ROOT / "data/processed/a_share_framework_review_v35"


def load(path):
    return json.loads(Path(path).read_text())


def register():
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        ROOT / "config/final_multifold_v32.yaml",
        ROOT / "config/portfolio_execution_v34.yaml",
        ROOT / "config/close5d_framework_transfer_repaired_v24.yaml",
        ROOT / "config/research_access_policy.yaml",
        replay.CONFIG,
        replay.EXECUTION_CONFIG,
        ROOT / "scripts/run_close1d_research_replay.py",
        ROOT / "scripts/stage_close1d_research_replay.py",
        ROOT / "scripts/run_final_multifold.py",
        ROOT / "scripts/research_framework_review_v35.py",
        P32 / "inputs/manifest.json",
        P34 / "risk_manifest.json",
        P35 / "review.json",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    for year in CFG["folds"]:
        files += [
            P32 / f"fold_{year}/scores/manifest.json",
            P32 / f"fold_{year}/controller/manifest.json",
            P34 / f"fold_{year}/inputs/manifest.json",
        ]
        files += [
            P32 / f"fold_{year}/fit_cache/{model}.json" for model in CFG["base_models"]
        ]
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))},
            new_comparison_outcomes_accessed_before_registration=False,
            historical_selection_disclosure="2010-2024 already used; this registration does not create pristine validation.",
        ),
    )


def check_inputs():
    im = load(P32 / "inputs/manifest.json")
    for name in ["rankx.npy", "context.npz", "keys.parquet"]:
        checked_file(P32 / "inputs" / name, im["files"][name])
    return im


def common_mask(ctx, cutoff):
    return matured_mask(ctx["dates"], ctx["known5"], ctx["y5"], cutoff) & matured_mask(
        ctx["dates"], ctx["known1"], ctx["y1"], cutoff
    )


def fit_inner(year):
    out = P / f"oof/year_{year}"
    if (out / "manifest.json").exists():
        verify_cached_bundle(out, load(out / "manifest.json"))
        return
    out.mkdir(parents=True, exist_ok=True)
    ctx = np.load(P32 / "inputs/context.npz")
    dates = ctx["dates"]
    assert_research_dates(dates)
    cutoff = f"{year}-01-01"
    mask = common_mask(ctx, cutoff)
    rows = np.flatnonzero(
        (dates >= np.datetime64(cutoff)) & (dates < np.datetime64(f"{year+1}-01-01"))
    )
    x = np.load(P32 / "inputs/rankx.npy", mmap_mode="r")
    d = dates[mask]
    y = training_targets(ctx["y5"][mask], d, "demeaned")
    _, inverse, counts = np.unique(d, return_inverse=True, return_counts=True)
    weights = len(d) / (len(counts) * counts[inverse])
    params = yaml.safe_load((ROOT / "config/final_multifold_v32.yaml").read_text())[
        "final_model"
    ]
    models = dict(
        ridge=Ridge(alpha=CFG["oof"]["ridge_penalty_per_unit_weight"] * weights.sum()),
        xgb_final=XGBRegressor(**params, objective="reg:squarederror", n_jobs=12),
    )
    train, test = x[mask], x[rows]
    outputs, fitted = {"rows": rows}, {}
    for name, model in models.items():
        with threadpool_limits(limits=12), warnings.catch_warnings(
            record=True
        ) as caught:
            warnings.simplefilter("always")
            model.fit(train, y, sample_weight=weights)
            outputs[name] = model.predict(test).astype(float)
        if caught or not np.isfinite(outputs[name]).all():
            raise ValueError(
                f"OOF fit warning/nonfinite output: {year}/{name}: {caught}"
            )
        joblib.dump(model, out / f"{name}.joblib")
        fitted[name] = model.get_params()
    np.savez_compressed(out / "predictions.npz", **outputs)
    write_json(
        out / "manifest.json",
        dict(
            holdout_accessed=False,
            prediction_year=year,
            training_cutoff_exclusive=cutoff,
            training_rows=int(mask.sum()),
            last_label_known=str(ctx["known5"][mask].max()),
            models=fitted,
            inputs_sha256=digest(P32 / "inputs/manifest.json"),
            files={p.name: digest(p) for p in out.iterdir() if p.is_file()},
        ),
    )
    print("OOF inner year ready", year, len(rows), flush=True)


def outer_raw(year, models=None):
    models = CFG["base_models"] if models is None else models
    im = load(P32 / "inputs/manifest.json")
    first = im["folds"][str(year)]["first"]
    predictions = {}
    for model in models:
        path = P32 / f"fold_{year}/fit_cache/{model}.npz"
        receipt = load(path.with_suffix(".json"))
        checked_file(path, receipt["sha256"])
        checked_file(
            P32 / "inputs/manifest.json", receipt["fingerprint"]["inputs_sha256"]
        )
        checked_file(
            P32 / f"fold_{year}/models/{model}.joblib", receipt["model_sha256"]
        )
        if receipt["warnings"] or receipt["fingerprint"]["fold"] != year:
            raise ValueError("Unreviewed fit source")
        predictions[model] = np.load(path)[model]
    return first, predictions


def meta_weight(year, ctx):
    cutoff = f"{year}-01-01"
    all_rows, a, b, trained, sources = [], [], [], [], {}
    for inner in range(CFG["oof"]["first_year"], year):
        if inner < 2020:
            root = P / f"oof/year_{inner}"
            m = load(root / "manifest.json")
            verify_cached_bundle(root, m)
            if m["last_label_known"] >= m["training_cutoff_exclusive"]:
                raise ValueError("OOF base fit used immature training labels")
            array = np.load(root / "predictions.npz")
            rows = array["rows"]
            av, bv = array["xgb_final"], array["ridge"]
            sources[str(root.relative_to(ROOT))] = digest(root / "manifest.json")
        else:
            first, raw = outer_raw(inner, ["xgb_final", "ridge"])
            rows = np.flatnonzero(
                (ctx["dates"] >= np.datetime64(f"{inner}-01-01"))
                & (ctx["dates"] < np.datetime64(f"{inner+1}-01-01"))
            )
            av, bv = raw["xgb_final"][rows - first], raw["ridge"][rows - first]
            sources[f"v32/fold_{inner}"] = {
                name: digest(P32 / f"fold_{inner}/fit_cache/{name}.json")
                for name in raw
            }
        if (ctx["dates"][rows] < np.datetime64(f"{inner}-01-01")).any() or (
            ctx["dates"][rows] >= np.datetime64(f"{inner+1}-01-01")
        ).any():
            raise ValueError("OOF rows outside declared prediction year")
        all_rows.append(rows)
        a.append(av)
        b.append(bv)
        trained.append(np.full(len(rows), np.datetime64(f"{inner}-01-01")))
    rows = np.concatenate(all_rows)
    eligible = common_mask(ctx, cutoff)[rows]
    target = np.full(len(rows), np.nan)
    target[eligible] = training_targets(
        ctx["y5"][rows[eligible]], ctx["dates"][rows[eligible]], "demeaned"
    )
    w, trace = fit_oof_pair(
        np.concatenate(a),
        np.concatenate(b),
        target,
        ctx["dates"][rows],
        ctx["known5"][rows],
        np.concatenate(trained),
        cutoff,
        shrinkage=CFG["oof"]["shrinkage"],
        prior=CFG["oof"]["prior_weight"],
        lower=CFG["oof"]["xgb_weight_bounds"][0],
        upper=CFG["oof"]["xgb_weight_bounds"][1],
    )
    return w, dict(**trace, oof_sources=sources)


def prepare_fold(year):
    root = P / f"fold_{year}/scores"
    if (root / "manifest.json").exists():
        verify_cached_bundle(root, load(root / "manifest.json"))
        return
    root.mkdir(parents=True, exist_ok=True)
    im = load(P32 / "inputs/manifest.json")
    first, raw = outer_raw(year)
    ctx = np.load(P32 / "inputs/context.npz")
    dates = ctx["dates"][first:]
    x = np.load(P32 / "inputs/rankx.npy", mmap_mode="r")
    cols = [
        im["factor_columns"].index(n)
        for n in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    risk = -x[first:, cols].mean(axis=1)
    table = pq.ParquetFile(P32 / "inputs/keys.parquet").read().slice(first)
    w, trace = meta_weight(year, ctx)
    recipes = {}
    matrix = np.column_stack([raw[n] for n in CFG["base_models"]])
    for name, recipe in CFG["recipes"].items():
        weights = (
            {"xgb_final": w, "ridge": 1 - w}
            if recipe["weights"] == "learned_xgb_ridge"
            else recipe["weights"]
        )
        coefficients = [weights.get(n, 0) for n in CFG["base_models"]]
        mixed, selection = mix_predictions(
            matrix, coefficients, dates, recipe["ranking"]
        )
        table = table.append_column(name + "_score", pa.array(selection + 0.65 * risk))
        table = table.append_column(name + "_raw_score", pa.array(mixed))
        recipes[name] = dict(weights=weights, ranking=recipe["ranking"])
    pq.write_table(table, root / "scores.parquet", compression="zstd")
    parent = load(P32 / f"fold_{year}/scores/manifest.json")
    # Anchor selection and raw-return channels must reproduce the original models.
    anchor = pq.ParquetFile(
        P32 / f"fold_{year}/scores" / parent["scores"]["path"]
    ).read(columns=[n + "_score" for n in CFG["base_models"]])
    for short, original in [
        ("xgb", "xgb_final"),
        ("ridge", "ridge"),
        ("rf", "rf"),
        ("extratrees", "extratrees"),
    ]:
        np.testing.assert_allclose(
            table[short + "_score"].to_numpy(),
            anchor[original + "_score"].to_numpy(),
            atol=1e-14,
            rtol=0,
        )
        np.testing.assert_array_equal(
            table[short + "_raw_score"].to_numpy(), raw[original]
        )
    write_json(
        root / "manifest.json",
        dict(
            **im["meta"],
            holdout_accessed=False,
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=trace["last_label_known"],
            meta_fit=trace,
            recipes=recipes,
            strategies={
                f"v36_{name}{suffix}": name + suffix + "_score"
                for name in recipes
                for suffix in ["", "_raw"]
            },
            scores=dict(path="scores.parquet", sha256=digest(root / "scores.parquet")),
            files={"scores.parquet": digest(root / "scores.parquet")},
            parent_manifest_sha256=digest(P32 / f"fold_{year}/scores/manifest.json"),
        ),
    )
    print("Ensemble fold prepared", year, "OOF XGB weight", round(w, 4), flush=True)


def prepare_continuous():
    root = P / "continuous/scores"
    if (root / "manifest.json").exists():
        verify_cached_bundle(root, load(root / "manifest.json"))
        return
    tables, segments, recipes_by_year = [], [], {}
    for year in CFG["folds"]:
        source = P / f"fold_{year}/scores"
        m = load(source / "manifest.json")
        recipes_by_year[str(year)] = m["recipes"]
        checked_file(source / m["scores"]["path"], m["scores"]["sha256"])
        tables.append(
            pq.read_table(
                source / m["scores"]["path"],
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
                source_manifest_sha256=digest(source / "manifest.json"),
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
        recipes_by_signal_year=recipes_by_year,
    )
    m.pop("recipes", None)
    m.pop("meta_fit", None)
    write_json(root / "manifest.json", m)


def policies(continuous):
    old, _, _ = old_design()
    result, rows = {}, []
    combinations = (
        [("joint_cash", "volume_impact")]
        if not continuous
        else [
            ("reference", "volume_impact"),
            ("joint_cash", "volume_impact"),
            ("joint_cash", "cautious"),
        ]
    )
    for recipe in CFG["recipes"]:
        for allocation, execution in combinations:
            p = dict(old[f"v35_xgb_final__{allocation}_{execution}"])
            p["source"] = f"v36_{recipe}"
            if allocation != "reference":
                p["weight_score_source"] = f"v36_{recipe}_raw"
            name = f"v36_{recipe}__{allocation}_{execution}"
            result[name] = p
            rows.append(
                dict(
                    strategy=name,
                    model=recipe,
                    allocation=allocation,
                    execution=execution,
                )
            )
    return result, rows


def replay_one(task):
    year, workers = task
    continuous = year is None
    root = P / ("continuous" if continuous else f"fold_{year}")
    out = root / "backtest"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    stage_fold(2020 if continuous else year, root / "market", root / "scores")
    settings, rows = policies(continuous)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policies.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    pd.DataFrame(rows).to_csv(out / "design.csv", index=False)
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(
        first_mark=date.fromisoformat(
            load(root / "market/manifest.json")["first_session"]
        ),
        fold="ensemble_continuous" if continuous else str(year),
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    ref = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    print("Ensemble replay", year, "cases", len(rows), flush=True)
    replay.run(
        root / "market",
        out / "runs",
        workers,
        ROOT / ref["execution"]["listing_notices"],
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
    )
    verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))


def run(workers=12):
    from research_review_platform_v35 import require_review_runtime

    require_review_runtime()
    register()
    check_inputs()
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(fit_inner, CFG["oof"]["new_inner_years"]))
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
