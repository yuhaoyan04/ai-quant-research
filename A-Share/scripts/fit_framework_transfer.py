"""Nine stock baselines on one matured, execution-aligned training cohort."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import warnings
import argparse
import joblib
from xgboost import XGBRegressor
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from threadpoolctl import threadpool_limits
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_manifest,
)
from quant_research.experiment_registry import sha256_file
from quant_research.close1d_baselines import (
    load_study,
    training_targets,
    daily_slices,
    spearman_columns,
    ic_weights,
    score_output,
)
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks
from stage_close1d_research_replay import load_json

CONFIG = ROOT / "config/close5d_framework_transfer_v23.yaml"
TRAIN = None
TEST = None
Y = None
WEIGHTS = None
TRAIN_DATES = None
RAW_Y = None
FINGERPRINT = None
OUTPUT = None


def fit_one(name):
    cache = OUTPUT / "fit_cache" / f"{name}.npz"
    receipt = cache.with_suffix(".json")
    if receipt.exists():
        old = load_json(receipt)
        assert old["fingerprint"] == FINGERPRINT and sha256_file(cache) == old["sha256"]
        return name, str(cache), old
    cfg = yaml.safe_load(CONFIG.read_text())
    if name == "factor":
        rows = [
            spearman_columns(TRAIN[day], RAW_Y[day], 30)
            for day in daily_slices(TRAIN_DATES)
        ]
        signed, mean_ic, n = ic_weights(np.vstack(rows))
        direction = np.sign(mean_ic) / TRAIN.shape[1]
        predictions = {"direction_equal": TEST @ direction, "ic_weight": TEST @ signed}
        audit = {
            "training_ic": mean_ic.tolist(),
            "training_ic_dates": n.tolist(),
            "direction_weights": direction.tolist(),
            "ic_weights": signed.tolist(),
        }
    else:
        forest = cfg["models"]["rf"]
        estimators = {
            "ols": lambda: LinearRegression(),
            "ridge": lambda: Ridge(alpha=0.01 * WEIGHTS.sum()),
            "lasso": lambda: Lasso(
                alpha=0.00002, precompute=True, max_iter=3000, tol=1e-6
            ),
            "elasticnet": lambda: ElasticNet(
                alpha=0.00004, l1_ratio=0.5, precompute=True, max_iter=3000, tol=1e-6
            ),
            "rf": lambda: RandomForestRegressor(**forest, n_jobs=16),
            "extratrees": lambda: ExtraTreesRegressor(**forest, n_jobs=16),
            "xgboost": lambda: XGBRegressor(
                **cfg["models"]["xgboost"], objective="reg:squarederror", n_jobs=16
            ),
        }
        with threadpool_limits(limits=16), warnings.catch_warnings(
            record=True
        ) as caught:
            warnings.simplefilter("always")
            model = estimators[name]()
            model.fit(TRAIN, Y, sample_weight=WEIGHTS)
            predictions = {name: model.predict(TEST).astype(np.float64)}
        model_path = OUTPUT / "models" / f"{name}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        audit = {
            "model_path": str(model_path.relative_to(OUTPUT)),
            "model_sha256": sha256_file(model_path),
            "warnings": [str(w.message) for w in caught],
            "iterations": (
                int(model.n_iter_)
                if getattr(model, "n_iter_", None) is not None
                else None
            ),
        }
        if any("converge" in str(w).lower() for w in audit["warnings"]):
            raise ValueError(f"{name} did not converge: {audit['warnings']}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **predictions)
    r = {"fingerprint": FINGERPRINT, "sha256": sha256_file(cache), **audit}
    receipt.write_text(json.dumps(r, indent=2) + "\n")
    print(name, "complete", flush=True)
    return name, str(cache), r


def run():
    global TRAIN, TEST, Y, WEIGHTS, TRAIN_DATES, RAW_Y, FINGERPRINT, OUTPUT
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    OUTPUT = ROOT / cfg["scores"]
    if (OUTPUT / "manifest.json").exists():
        return
    prepared = ROOT / cfg.get(
        "prepared", "data/processed/a_share_close1d_seasoned_inputs_v1"
    )
    m = load_json(prepared / "manifest.json")
    assert_research_manifest(m)
    assert not m["holdout_materialized"] and all(int(y) < 2025 for y in m["partitions"])
    study = load_study(prepared, m, "rankx")
    old, _ = research_target(study, m, "vwap5d")
    labels = ROOT / cfg.get(
        "labels", "data/processed/a_share_execution_window_labels_v8"
    )
    new, adapted = research_target(study, m, "vwap5d", labels)
    mask = old.masks["2020"] & new.masks["2020"]
    assert (
        mask.sum() == 5938415
        and new.known[mask].max() < np.datetime64("2020-01-01")
        and old.known[mask].max() < np.datetime64("2020-01-01")
    )
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    TRAIN, TEST = study.x[mask], study.x[first:]
    TRAIN_DATES = study.dates[mask]
    RAW_Y = new.y[mask]
    Y = training_targets(RAW_Y, TRAIN_DATES, "demeaned")
    _, counts = np.unique(TRAIN_DATES, return_counts=True)
    WEIGHTS = np.repeat(len(Y) / (len(counts) * counts), counts)
    FINGERPRINT = {
        "config_sha256": sha256_file(CONFIG),
        "prepared_sha256": sha256_file(prepared / "manifest.json"),
        "labels_sha256": sha256_file(labels / "manifest.json"),
        "training_rows": int(mask.sum()),
        "last_known": str(new.known[mask].max()),
    }
    print("Common matured training cohort", len(Y), "dates", len(counts), flush=True)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(
            pool.map(
                fit_one,
                ["ols", "ridge", "lasso", "elasticnet", "rf", "extratrees", "factor"]
                + (["xgboost"] if cfg.get("refit_xgboost") else []),
            )
        )
    predictions = {}
    fit_audits = {}
    for name, path, audit in results:
        predictions.update(
            {k: np.asarray(v, dtype=np.float64) for k, v in np.load(path).items()}
        )
        fit_audits[name] = audit
    source_m = {}
    if not cfg.get("refit_xgboost"):
        source = ROOT / "data/processed/a_share_execution_window_scores_v8"
        source_m = load_json(source / "manifest.json")
        assert source_m["parameters"] == cfg["models"]["xgboost"] and source_m[
            "training_rows"
        ] == len(Y)
        path = source / source_m["scores"]["path"]
        assert sha256_file(path) == source_m["scores"]["sha256"]
        book = pq.read_table(
            path, columns=["security_id", "trade_date", "available_date", "new_score"]
        )
        assert book.select(["security_id", "trade_date", "available_date"]).equals(
            study.keys.slice(first).select(
                ["security_id", "trade_date", "available_date"]
            )
        )
        predictions["xgboost"] = book["new_score"].to_numpy().astype(np.float64)
    assert set(predictions) == set(cfg["stock_models"])
    risk = -TEST[
        :,
        [
            m["factor_columns"].index(c)
            for c in [
                "volatility_60d",
                "downside_volatility_60d",
                "market_residual_vol_60d",
            ]
        ],
    ].mean(axis=1)
    scores = {}
    for name, prediction in predictions.items():
        raw = ranks(prediction.astype(np.float64), study.dates[first:])
        scores[f"{name}_plain"] = raw
        scores[f"{name}_defensive"] = raw + 0.65 * risk
    receipt = score_output(
        OUTPUT, Path("fitted"), scores, new, first, adapted["folds"]["2020"]["test"], 30
    )
    meta = {
        key: source_m[key]
        for key in [
            "holdout_accessed",
            "target",
            "fold",
            "transform",
            "minimum_listing_age_days",
            "listing_age_source_sha256",
            "listing_notices_sha256",
            "prepared_manifest_sha256",
        ]
        if key in source_m
    }
    output = {
        **meta,
        "holdout_accessed": False,
        "target": "vwap5d",
        "fold": "2020",
        "transform": "rankx",
        "minimum_listing_age_days": m["minimum_listing_age_days"],
        "listing_notices_sha256": m["listing_notices_sha256"],
        "listing_age_source_sha256": m["listing_age_source_sha256"],
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        **receipt,
        "protocol": cfg["protocol"],
        "factor_columns": m["factor_columns"],
        "strategies": {
            f"rankx_transfer_{name}_vwap5d": f"{name}_score" for name in scores
        },
        "training_rows": len(Y),
        "training_dates": len(counts),
        "training_last_known": str(new.known[mask].max()),
        "training_fingerprint": FINGERPRINT,
        "models": cfg["models"],
        "target_transform": "same-day training median demeaned, except factor IC sign/weights from raw return ranks",
        "label_window": ["14:50", "14:55"],
        "prediction_available_time": "previous signal close",
        "normalization": "float64 rank [-1,1], average ties; common finite cohort before label filtering",
        "fit_audits": fit_audits,
        "reused_xgboost_manifest_sha256": (
            None if cfg.get("refit_xgboost") else sha256_file(source / "manifest.json")
        ),
        "reused_xgboost_score": (
            None
            if cfg.get("refit_xgboost")
            else "new_score, exact five-minute target, identical common training cohort and parameters"
        ),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "manifest.partial").write_text(json.dumps(output, indent=2) + "\n")
    (OUTPUT / "manifest.partial").replace(OUTPUT / "manifest.json")
    print("Published", OUTPUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    CONFIG = parser.parse_args().config.resolve()
    run()
