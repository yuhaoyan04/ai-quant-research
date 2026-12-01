"""Prespecified matched-cohort factor, transform, objective and model comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.close1d_baselines import (
    load_study,
    training_targets,
    daily_slices,
    spearman_columns,
    ic_weights,
    score_output,
)
from quant_research.feature_expansion import NAMES, FAMILIES, cross_section
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_manifest,
)
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks

CONFIG = ROOT / "config/feature_platform_v28.yaml"
OUTPUT = ROOT / "data/processed/a_share_platform_study_v28"
XS = {}
YS = {}
DATES = None
WEIGHTS = None
FINGERPRINT = None
BASE = None


def recipes():
    jobs = []
    for feature in ("base", "pool"):
        for model in (
            "factor",
            "ols",
            "ridge",
            "lasso",
            "elasticnet",
            "rf",
            "extratrees",
            "xgboost",
        ):
            jobs.append(
                dict(
                    name=f"{feature}_{model}",
                    feature=feature,
                    model=model,
                    transform="rankx",
                    horizon=5,
                    loss="demeaned",
                )
            )
    for family in FAMILIES:
        jobs.append(
            dict(
                name=f"family_{family}",
                feature=family,
                model="ridge",
                transform="rankx",
                horizon=5,
                loss="demeaned",
            )
        )
    for transform in ("zscore", "madz", "gaussian"):
        for model in ("ridge", "xgboost"):
            jobs.append(
                dict(
                    name=f"{transform}_{model}",
                    feature="pool",
                    model=model,
                    transform=transform,
                    horizon=5,
                    loss="demeaned",
                )
            )
    for loss in ("rank", "huber"):
        jobs.append(
            dict(
                name=f"loss_{loss}",
                feature="pool",
                model="xgboost",
                transform="rankx",
                horizon=5,
                loss=loss,
            )
        )
    for h in (1, 10):
        jobs.append(
            dict(
                name=f"horizon_{h}",
                feature="pool",
                model="xgboost",
                transform="rankx",
                horizon=h,
                loss="demeaned",
            )
        )
    for model in ("rf", "extratrees", "xgboost"):
        jobs.append(
            dict(
                name=f"deep_{model}",
                feature="pool",
                model=model,
                transform="rankx",
                horizon=5,
                loss="demeaned",
                deep=True,
            )
        )
    return jobs


def fit_one(job):
    name = job["name"]
    cache = OUTPUT / "fit_cache" / f"{name}.npz"
    receipt = cache.with_suffix(".json")
    fingerprint = {**FINGERPRINT, "recipe": job}
    if receipt.exists():
        old = json.loads(receipt.read_text())
        assert old["fingerprint"] == fingerprint and sha256_file(cache) == old["sha256"]
        return name, str(cache), old
    x, test = XS[job["transform"]]
    columns = list(range(61)) if job["feature"] == "base" else list(range(93))
    if job["feature"] in FAMILIES:
        columns = list(range(61)) + [
            61 + j
            for j, c in enumerate(NAMES)
            if any(c.startswith(b + "_") for b in FAMILIES[job["feature"]])
        ]
    x = np.ascontiguousarray(x[:, columns])
    test = np.ascontiguousarray(test[:, columns])
    raw = YS[job["horizon"]]
    modelname = job["model"]
    audit = {}
    if modelname == "factor":
        daily = np.vstack(
            [spearman_columns(x[day], raw[day], 30) for day in daily_slices(DATES)]
        )
        signed, mean, n = ic_weights(daily)
        direction = np.sign(mean) / len(columns)
        preds = {
            f"{job['feature']}_direction_equal": test @ direction,
            f"{job['feature']}_ic_weight": test @ signed,
        }
        audit = {
            "mean_train_ic": mean.tolist(),
            "ic_days": n.tolist(),
            "columns": columns,
            "weights": signed.tolist(),
            "directions": direction.tolist(),
        }
    else:
        y = training_targets(
            raw, DATES, "rank" if job["loss"] == "rank" else "demeaned"
        )
        forest = dict(BASE["models"]["rf"])
        boost = dict(BASE["models"]["xgboost"])
        cfg = yaml.safe_load(CONFIG.read_text())
        if job.get("deep"):
            forest.update(cfg["prespecified"]["deeper_forest"])
            boost.update(cfg["prespecified"]["deeper_boost"])
        if job["loss"] == "huber":
            boost.update(
                objective="reg:pseudohubererror", huber_slope=0.03, base_score=0.0
            )
        else:
            boost["objective"] = "reg:squarederror"
        options = {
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
            "xgboost": lambda: XGBRegressor(**boost, n_jobs=16),
        }
        with threadpool_limits(limits=16), warnings.catch_warnings(
            record=True
        ) as caught:
            warnings.simplefilter("always")
            model = options[modelname]()
            model.fit(x, y, sample_weight=WEIGHTS)
            prediction = model.predict(test)
        if any("converge" in str(w.message).lower() for w in caught):
            raise ValueError(f"{name} did not converge")
        path = OUTPUT / "models" / f"{name}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        preds = {name: prediction.astype(float)}
        audit = {
            "model_sha256": sha256_file(path),
            "parameters": model.get_params(),
            "warnings": [str(w.message) for w in caught],
        }
    for v in preds.values():
        assert np.isfinite(v).all()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **preds)
    out = {"fingerprint": fingerprint, "sha256": sha256_file(cache), **audit}
    receipt.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("Fit finished", name, flush=True)
    return name, str(cache), out


def run(workers):
    global XS, YS, DATES, WEIGHTS, FINGERPRINT, BASE
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    if (OUTPUT / "scores/manifest.json").exists():
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = recipes()
    (OUTPUT / "design.json").write_text(json.dumps(jobs, indent=2) + "\n")
    prepared = ROOT / cfg["prepared"]
    pm = json.loads((prepared / "manifest.json").read_text())
    assert_research_manifest(pm)
    study = load_study(prepared, pm, "rankx")
    targets = {}
    adapted = None
    for h in (1, 5, 10):
        targets[h], adapt = research_target(
            study, pm, f"vwap{h}d", ROOT / "data/processed/a_share_platform_labels_v28"
        )
        adapted = adapt if h == 5 else adapted
    old, _ = research_target(study, pm, "vwap5d")
    mask = old.masks["2020"].copy()
    for target in targets.values():
        mask &= target.masks["2020"]
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    DATES = study.dates[mask]
    YS = {h: s.y[mask] for h, s in targets.items()}
    _, counts = np.unique(DATES, return_counts=True)
    WEIGHTS = np.repeat(len(DATES) / (len(counts) * counts), counts)
    feature_root = ROOT / cfg["features"]
    fm = json.loads((feature_root / "manifest.json").read_text())
    matrix = np.empty((len(study.x), 93))
    matrix[:, :61] = study.x
    alternatives = {
        name: np.empty_like(matrix) for name in ("zscore", "madz", "gaussian")
    }
    cursor = 0
    raw_stats = []
    for year, part in sorted(pm["partitions"].items()):
        p = feature_root / fm["partitions"][year]["path"]
        assert sha256_file(p) == fm["partitions"][year]["sha256"]
        new = pq.ParquetFile(p).read().to_pandas(date_as_object=False)
        keys = (
            study.keys.slice(cursor, len(new))
            .select(["security_id", "trade_date"])
            .to_pandas(date_as_object=False)
        )
        assert new[["security_id", "trade_date"]].equals(keys)
        raw = (
            pq.ParquetFile(ROOT / cfg["daily"] / f"daily/year={year}/data.parquet")
            .read(columns=["security_id", "trade_date", *pm["factor_columns"]])
            .to_pandas(date_as_object=False)
        )
        base = keys.merge(
            raw, on=["security_id", "trade_date"], how="left", validate="one_to_one"
        )
        values = np.column_stack(
            [base[pm["factor_columns"]].to_numpy(), new[NAMES].to_numpy()]
        )
        raw_stats.append(
            dict(
                year=int(year),
                rows=len(new),
                missing=int(np.isnan(values).sum()),
                infinite=int(np.isinf(values).sum()),
            )
        )
        for day in daily_slices(study.dates[cursor : cursor + len(new)]):
            index = slice(cursor + day.start, cursor + day.stop)
            matrix[index, 61:] = cross_section(values[day, 61:], "rankx")
            for name in alternatives:
                alternatives[name][index] = cross_section(values[day], name)
        cursor += len(new)
        print("Prepared 93-factor transforms", year, flush=True)
    assert cursor == len(matrix) and np.isfinite(matrix).all()
    XS = {
        "rankx": (matrix[mask], matrix[first:]),
        **{name: (x[mask], x[first:]) for name, x in alternatives.items()},
    }
    del alternatives
    FINGERPRINT = {
        "config_sha256": sha256_file(CONFIG),
        "runner_sha256": sha256_file(Path(__file__)),
        "features_sha256": sha256_file(feature_root / "manifest.json"),
        "prepared_sha256": sha256_file(prepared / "manifest.json"),
        "labels_sha256": sha256_file(
            ROOT / "data/processed/a_share_platform_labels_v28/manifest.json"
        ),
        "training_rows": int(mask.sum()),
        "last_known": {str(h): str(s.known[mask].max()) for h, s in targets.items()},
    }
    BASE = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    (OUTPUT / "protocol.json").write_text(
        json.dumps(
            {
                **FINGERPRINT,
                "cohort": "Intersection of 1/5/10d matured labels plus prior 10-minute 5d eligibility, used identically for every recipe",
                "training_dates": len(counts),
                "original_training_rows": int(targets[5].masks["2020"].sum()),
                "input_diagnostics": raw_stats,
                "holdout_accessed": False,
                "risk_controller": "Frozen v24 market Ridge; all stock scores same 0.65 low-volatility overlay",
            },
            indent=2,
        )
        + "\n"
    )
    # Training-only redundancy diagnostic, equally spaced deterministic rows.
    sampled = XS["rankx"][0][np.linspace(0, len(DATES) - 1, 200000, dtype=int)]
    corr = np.corrcoef(sampled, rowvar=False)
    np.fill_diagonal(corr, 0)
    cols = pm["factor_columns"] + NAMES
    redundancy = pd.DataFrame(
        {
            "factor": cols,
            "most_correlated_factor": [cols[i] for i in abs(corr).argmax(axis=1)],
            "max_abs_train_corr": abs(corr).max(axis=1),
        }
    )
    redundancy.to_csv(OUTPUT / "training_redundancy.csv", index=False)
    print(
        "Matched matured training",
        mask.sum(),
        "dates",
        len(counts),
        "jobs",
        len(jobs),
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(fit_one, jobs))
    predictions = {}
    audits = {}
    for name, path, audit in results:
        with np.load(path) as a:
            predictions.update({k: a[k] for k in a.files})
        audits[name] = audit
    # Fixed, family-balanced rank ensembles: no research-return-fitted weights.
    groups = {
        "linear": ["pool_ols", "pool_ridge", "pool_lasso", "pool_elasticnet"],
        "bagging": ["pool_rf", "pool_extratrees"],
        "boosting": ["pool_xgboost"],
    }
    ensemble = {
        g: np.mean(
            [ranks(predictions[k], study.dates[first:]) for k in members], axis=0
        )
        for g, members in groups.items()
    }
    predictions.update({f"ensemble_{g}": v for g, v in ensemble.items()})
    predictions["ensemble_balanced"] = np.mean(list(ensemble.values()), axis=0)
    risk = -study.x[
        first:,
        [
            pm["factor_columns"].index(c)
            for c in [
                "volatility_60d",
                "downside_volatility_60d",
                "market_residual_vol_60d",
            ]
        ],
    ].mean(axis=1)
    scores = {
        name: ranks(pred.astype(float), study.dates[first:]) + 0.65 * risk
        for name, pred in predictions.items()
    }
    # Preserve model-key availability through the last research signal, even if Y has not matured.
    root = OUTPUT / "scores"
    root.mkdir(parents=True, exist_ok=True)
    receipt = score_output(
        root,
        Path("fitted"),
        scores,
        targets[5],
        first,
        adapted["folds"]["2020"]["test"],
        30,
    )
    meta = {
        k: pm[k]
        for k in [
            "minimum_listing_age_days",
            "listing_notices_sha256",
            "listing_age_source_sha256",
        ]
    }
    out = {
        **meta,
        **receipt,
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "protocol": "platform_study_v28",
        "strategies": {f"rankx_platform_{n}": f"{n}_score" for n in scores},
        "factor_columns": cols,
        "training_rows": int(mask.sum()),
        "fit_audits": audits,
        "fingerprint": FINGERPRINT,
    }
    (root / "manifest.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    for feature in ("base", "pool"):
        a = audits[f"{feature}_factor"]
        names = cols[:61] if feature == "base" else cols
        pd.DataFrame(
            {
                "factor": names,
                "mean_train_ic": a["mean_train_ic"],
                "training_ic_days": a["ic_days"],
            }
        ).to_csv(OUTPUT / f"{feature}_training_ic.csv", index=False)
    print("Completed scores", len(scores), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.workers)
