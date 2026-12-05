"""Reproducible paired label/model study. Never writes to the frozen parent.

The job manifest is frozen before outcomes. Identical adaptive fits are shared
across calendar block sizes. All predictions include the full signal-day pool;
missing future labels affect training/evaluation only, never prediction rows.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
)
from threadpoolctl import threadpool_limits
import yaml

from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from quant_research.close1d_preprocessing import impute_screened_day, transform_day
from quant_research.close1d_baselines import daily_slices, spearman_columns
from fit_rich_factor_study import write_json

CFG_PATH = ROOT / os.environ.get("PAIRED_RESEARCH_CONFIG", "config/end_to_end_v51.yaml")
CFG = yaml.safe_load(CFG_PATH.read_text())
P = ROOT / CFG["output"]
DATA = ROOT / CFG["parent"]
YRECIPES = ["raw", "median", "z", "rank"]
MODELS = CFG["models"]
CTX = {}


def target_versions(y):
    """One day's observed training targets. Nonfinite outcomes remain missing."""
    result = np.full((len(y), 4), np.nan)
    valid = np.isfinite(y)
    a = np.asarray(y[valid], float)
    if not len(a):
        return result
    result[valid, 0] = a
    result[valid, 1] = a - np.median(a)
    sd = a.std(ddof=0)
    result[valid, 2] = np.clip((a - a.mean()) / sd, -3, 3) if sd > 0 else 0
    result[valid, 3] = 2 * (rankdata(a) - 1) / max(1, len(a) - 1) - 1
    return result


def months():
    return pd.date_range("2020-01-01", "2024-12-01", freq="MS")


def tasks():
    """All fixed fits; no selection on an outcome can add a task silently."""
    out = []
    for label in CFG["labels"]:
        for year in CFG["folds"]:
            for model in MODELS + CFG["factor_baselines"]:
                out.append(
                    (
                        label,
                        model,
                        "rank",
                        "median",
                        "2010-01-01",
                        f"{year}-01-01",
                        "2025-01-01",
                        "core",
                    )
                )
            for model in CFG["ablation_models"]:
                for x in CFG["x_ablation"]:
                    out.append(
                        (
                            label,
                            model,
                            x,
                            "median",
                            "2010-01-01",
                            f"{year}-01-01",
                            "2025-01-01",
                            "x",
                        )
                    )
                for y in CFG["y_ablation"]:
                    out.append(
                        (
                            label,
                            model,
                            "rank",
                            y,
                            "2010-01-01",
                            f"{year}-01-01",
                            "2025-01-01",
                            "y",
                        )
                    )
        for day in months():
            # Jan/Jul fits predict six months; Apr/Oct three; others one.
            span = 6 if day.month in (1, 7) else 3 if day.month in (4, 10) else 1
            end = min(day + pd.DateOffset(months=span), pd.Timestamp("2025-01-01"))
            for years in (None, 5, 8):
                start = (
                    pd.Timestamp("2010-01-01")
                    if years is None
                    else day - pd.DateOffset(years=years)
                )
                for model in CFG["ablation_models"]:
                    out.append(
                        (
                            label,
                            model,
                            "rank",
                            "median",
                            str(start.date()),
                            str(day.date()),
                            str(end.date()),
                            "adaptive",
                        )
                    )
    return out


def task_id(t):
    label, model, x, y, start, cut, end, group = t
    return f"{label}__{model}__{x}_{y}__{start}_{cut}_{end}__{group}"


def register():
    from quant_research.research_boundary import require_sealed_research_policy

    require_sealed_research_policy(CFG)
    assert CFG["research_end_exclusive"] == "2025-01-01" and not CFG["holdout_accessed"]
    P.mkdir(parents=True, exist_ok=True)
    release = json.loads((DATA / "release.json").read_text())
    assert (
        release["status"] == "FROZEN_FOR_RESEARCH"
        and not release["holdout_outcomes_accessed"]
    )
    freeze_plan(
        P / "plan.json",
        dict(
            config=CFG,
            config_sha256=digest(CFG_PATH),
            parent_release_sha256=digest(DATA / "release.json"),
            tasks=[dict(id=task_id(t), spec=t) for t in tasks()],
            short_warning="Conditional borrowing, not verified historical locates",
            opening_warning="Official opening fill is conditional; first-5m volume does not establish auction capacity",
        ),
    )


def prepare():
    register()
    dest = P / "inputs"
    dest.mkdir(exist_ok=True)
    if (dest / "manifest.json").exists():
        return
    k = pd.read_parquet(DATA / "models/inputs/keys.parquet")
    k.trade_date = pd.to_datetime(k.trade_date).astype("datetime64[ns]")
    assert k.trade_date.max() < pd.Timestamp("2025-01-01")
    parent = json.loads((DATA / "models/inputs/manifest.json").read_text())
    names = parent["factor_columns"]
    n, nf = len(k), len(names)
    arrays = {
        kind: np.lib.format.open_memmap(
            dest / f"{kind}.npy", mode="w+", dtype="float32", shape=(n, nf)
        )
        for kind in ("raw", "rank", "z")
    }
    targets = {
        label: np.lib.format.open_memmap(
            dest / f"{label}.npy", mode="w+", dtype="float64", shape=(n, 4)
        )
        for label in CFG["labels"]
    }
    audits = []
    for year in range(2010, 2025):
        positions = np.flatnonzero(k.trade_date.dt.year.to_numpy() == year)
        f = pd.read_parquet(
            DATA / f"daily/year={year}/data.parquet",
            columns=[
                "security_id",
                "trade_date",
                "label5d_known_date",
                *CFG["labels"],
                *names,
            ],
        )
        f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
        f = (
            f.set_index(["trade_date", "security_id"])
            .loc[
                pd.MultiIndex.from_frame(
                    k.iloc[positions][["trade_date", "security_id"]]
                )
            ]
            .reset_index()
        )
        assert np.array_equal(
            f.security_id.to_numpy(), k.security_id.iloc[positions].to_numpy()
        )
        v = f[names].to_numpy(copy=True)
        missing = int(np.isnan(v).sum())
        for sl in daily_slices(f.trade_date.to_numpy()):
            impute_screened_day(v[sl])
            r, z = transform_day(v[sl])
            arrays["rank"][positions[sl]] = r
            arrays["z"][positions[sl]] = z
            for label in targets:
                targets[label][positions[sl]] = target_versions(f[label].to_numpy()[sl])
        assert not np.isinf(
            v
        ).any(), "Keep source infinities; implement explicit finite model encoding if encountered"
        arrays["raw"][positions] = v
        k.loc[positions, "known5"] = pd.to_datetime(f.label5d_known_date).to_numpy()
        for label in targets:
            k.loc[positions, label] = f[label].to_numpy()
        audits.append(dict(year=year, rows=len(f), missing_filled=missing))
        print("Prepared paired labels", year, len(f), flush=True)
    for a in [*arrays.values(), *targets.values()]:
        a.flush()
    k.to_parquet(dest / "keys.parquet", index=False)
    # float32 rank conversion must not reorder any ties relative to the parent.
    old = np.load(DATA / "models/inputs/rankx.npy", mmap_mode="r")
    for l in range(0, n, 200000):
        assert np.array_equal(
            arrays["rank"][l : l + 200000], old[l : l + 200000].astype("float32")
        )
    pd.DataFrame(audits).to_csv(dest / "preparation.csv", index=False)
    write_json(
        dest / "manifest.json",
        dict(
            rows=n,
            factor_columns=names,
            parent_release_sha256=digest(DATA / "release.json"),
            files={p.name: digest(p) for p in dest.glob("*.npy")},
            keys_sha256=digest(dest / "keys.parquet"),
            source_sha256=digest(Path(__file__)),
            holdout_accessed=False,
        ),
    )


def context():
    if CTX:
        return CTX
    d = P / "inputs"
    k = pd.read_parquet(d / "keys.parquet")
    m = json.loads((d / "manifest.json").read_text())
    CTX.update(
        keys=k,
        dates=k.trade_date.to_numpy().astype("datetime64[ns]"),
        known=pd.to_datetime(k.known5).to_numpy(),
        names=m["factor_columns"],
    )
    CTX["slices"] = list(daily_slices(CTX["dates"]))
    CTX["day_dates"] = CTX["dates"][[s.start for s in CTX["slices"]]]
    CTX["day_known"] = CTX["known"][[s.start for s in CTX["slices"]]]
    CTX["x"] = {x: np.load(d / f"{x}.npy", mmap_mode="r") for x in ("raw", "rank", "z")}
    CTX["y"] = {y: np.load(d / f"{y}.npy", mmap_mode="r") for y in CFG["labels"]}
    return CTX


def statistics_one(task):
    xname, label = task
    c = context()
    folder = P / "statistics"
    folder.mkdir(exist_ok=True)
    dest = folder / f"{xname}_{label}.npz"
    if dest.exists():
        return
    n, nf = len(c["slices"]), len(c["names"])
    grams = np.zeros((n, nf + 1, nf + 1))
    cross = np.zeros((n, nf + 1, 4))
    means = np.zeros((n, 4))
    rows = np.zeros(n, dtype=int)
    ics = np.full((n, nf), np.nan)
    with threadpool_limits(limits=4):
        for i, sl in enumerate(c["slices"]):
            y = c["y"][label][sl]
            valid = np.isfinite(y[:, 0])
            rows[i] = valid.sum()
            if not rows[i]:
                continue
            x = np.column_stack(
                [np.ones(rows[i]), c["x"][xname][sl][valid].astype(float)]
            )
            grams[i] = x.T @ x / rows[i]
            cross[i] = x.T @ y[valid] / rows[i]
            means[i] = np.mean(y[valid], axis=0)
            if xname == "rank":
                ics[i] = spearman_columns(x[:, 1:], y[valid, 0], 30)
    np.savez(dest, gram=grams, cross=cross, counts=rows, ic=ics, ymean=means)
    print("Daily sufficient statistics", xname, label, flush=True)


def linear_coefficients(gram, cross, model, *, raw=False):
    """Date-equal loss; intercept unpenalized. L1 uses cyclic coordinate descent."""
    nf = len(cross) - 1
    mean = gram[0, 1:]
    sy = cross[0]
    g = gram[1:, 1:] - np.outer(mean, mean)
    b = cross[1:] - mean * sy
    scale = np.sqrt(np.maximum(np.diag(g), 0)) if raw else np.ones(nf)
    scale[scale < 1e-15] = 1
    g = g / scale[:, None] / scale[None, :]
    b = b / scale
    if model == "ols":
        coef = np.linalg.lstsq(g, b, rcond=1e-10)[0]
        iterations = 1
    elif model == "ridge":
        coef = np.linalg.solve(g + 0.01 * np.eye(nf), b)
        iterations = 1
    else:
        alpha, l1 = (0.00002, 1.0) if model == "lasso" else (0.00004, 0.5)
        coef = np.zeros(nf)
        # Maintain G*beta instead of a fresh full product per coordinate.
        product = np.zeros(nf)
        for iterations in range(1, 100001):
            change = 0.0
            for j in range(nf):
                residual = b[j] - product[j] + g[j, j] * coef[j]
                den = g[j, j] + alpha * (1 - l1)
                new = (
                    np.sign(residual) * max(abs(residual) - alpha * l1, 0) / den
                    if den > 1e-20
                    else 0
                )
                delta = new - coef[j]
                product += g[:, j] * delta
                coef[j] = new
                change = max(change, abs(delta))
            gradient = b - product - alpha * (1 - l1) * coef
            stationarity = np.where(
                coef != 0,
                np.abs(gradient - alpha * l1 * np.sign(coef)),
                np.maximum(np.abs(gradient) - alpha * l1, 0),
            )
            if stationarity.max() < 1e-9:
                break
        else:
            # Nearly duplicate factors can move coefficients along a flat
            # direction while predictions and the convex objective have already
            # converged. Polish the SAME objective with a second solver.
            from scipy.optimize import minimize

            def objective(uv):
                w = uv[:nf] - uv[nf:]
                gw = g @ w - b + alpha * (1 - l1) * w
                value = (
                    0.5 * w @ (g @ w)
                    - b @ w
                    + alpha * l1 * uv.sum()
                    + 0.5 * alpha * (1 - l1) * (w @ w)
                )
                return value, np.r_[gw + alpha * l1, -gw + alpha * l1]

            result = minimize(
                objective,
                np.r_[np.maximum(coef, 0), np.maximum(-coef, 0)],
                jac=True,
                bounds=[(0, None)] * (2 * nf),
                method="L-BFGS-B",
                options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10, maxls=50),
            )
            coef = result.x[:nf] - result.x[nf:]
            gradient = b - g @ coef - alpha * (1 - l1) * coef
            error = np.where(
                coef != 0,
                np.abs(gradient - alpha * l1 * np.sign(coef)),
                np.maximum(np.abs(gradient) - alpha * l1, 0),
            ).max()
            if error > 1e-8:
                raise RuntimeError(f"L1 stationarity certificate failed: {error}")
    coef = coef / scale
    return np.r_[sy - mean @ coef, coef], iterations


def tree_model(name):
    if name == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.035,
            min_child_weight=256,
            subsample=0.75,
            colsample_bytree=0.8,
            reg_lambda=100,
            tree_method="hist",
            max_bin=128,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4,
        )
    if name == "gbdt":
        return HistGradientBoostingRegressor(
            max_iter=240,
            max_leaf_nodes=31,
            max_depth=6,
            learning_rate=0.04,
            min_samples_leaf=256,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=240,
            depth=6,
            learning_rate=0.04,
            l2_leaf_reg=100,
            loss_function="RMSE",
            bootstrap_type="Bernoulli",
            subsample=0.75,
            random_seed=42,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
    klass = RandomForestRegressor if name == "rf" else ExtraTreesRegressor
    return klass(
        n_estimators=128,
        max_depth=12,
        min_samples_leaf=256,
        max_features=0.5,
        bootstrap=True,
        max_samples=CFG.get("forest_bootstrap_fraction", 0.25),
        random_state=42,
        n_jobs=4,
    )


def fit_one(t):
    label, name, xname, yname, start, cut, end, group = t
    out = P / "fits" / task_id(t)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").exists():
        r = json.loads((out / "receipt.json").read_text())
        assert (
            r["task"] == list(t)
            and digest(out / "prediction.npy") == r["prediction_sha256"]
        )
        return r["result"]
    c = context()
    idx = np.flatnonzero(
        (c["dates"] >= np.datetime64(start))
        & (c["dates"] < np.datetime64(cut))
        & (c["known"] < np.datetime64(cut))
        & np.isfinite(c["y"][label][:, 0])
    )
    daymask = (
        (c["day_dates"] >= np.datetime64(start))
        & (c["day_dates"] < np.datetime64(cut))
        & (c["day_known"] < np.datetime64(cut))
    )
    first, last = np.searchsorted(
        c["dates"], np.array([cut, end], dtype="datetime64[ns]")
    )
    assert len(idx) > 0 and (c["known"][idx] < np.datetime64(cut)).all()
    yindex = YRECIPES.index(yname)
    tic = time.monotonic()
    with threadpool_limits(limits=4):
        if name in ("ols", "ridge", "lasso", "elasticnet"):
            stats = np.load(P / "statistics" / f"{xname}_{label}.npz")
            selected = daymask & (stats["counts"] > 0)
            coef, iterations = linear_coefficients(
                stats["gram"][selected].mean(axis=0),
                stats["cross"][selected, :, yindex].mean(axis=0),
                name,
                raw=xname == "raw",
            )
            pred = c["x"][xname][first:last] @ coef[1:] + coef[0]
            joblib.dump(
                dict(coefficients=coef, iterations=iterations), out / "model.joblib"
            )
            params = dict(
                loss="equal-date weighted MSE; unpenalized intercept",
                iterations=iterations,
                raw_training_scale=xname == "raw",
            )
        elif name in CFG["factor_baselines"]:
            stats = np.load(P / "statistics" / f"rank_{label}.npz")
            ic = np.nanmean(stats["ic"][daymask], axis=0)
            ic = np.nan_to_num(ic)
            w = np.sign(ic) if "equal" in name else ic
            w = w / max(np.abs(w).sum(), 1e-30)
            source = "z" if name.startswith("z_") else "rank"
            pred = c["x"][source][first:last] @ w
            pd.DataFrame(dict(factor=c["names"], train_ic=ic, weight=w)).to_csv(
                out / "factor_weights.csv", index=False
            )
            params = dict(
                training_ic_last_known=str(c["known"][idx].max()),
                direction_fit="train only",
            )
        else:
            model = tree_model(name)
            x = c["x"][xname][idx]
            y = c["y"][label][idx, yindex]
            _, counts = np.unique(c["dates"][idx], return_counts=True)
            w = np.repeat(len(idx) / (len(counts) * counts), counts)
            model.fit(x, y, sample_weight=w)
            pred = model.predict(c["x"][xname][first:last])
            params = model.get_params()
            joblib.dump(model, out / "model.joblib")
    pred = np.asarray(pred, dtype="float32")
    assert np.isfinite(pred).all()
    np.save(out / "prediction.npy", pred)
    daily = []
    for sl in daily_slices(c["dates"][first:last]):
        y = c["y"][label][first:last, 0][sl]
        valid = np.isfinite(y)
        ic = (
            float(np.corrcoef(rankdata(pred[sl][valid]), rankdata(y[valid]))[0, 1])
            if valid.sum() >= 30 and np.ptp(pred[sl][valid]) > 0
            else np.nan
        )
        daily.append(
            dict(
                date=str(c["dates"][first + sl.start])[:10],
                ic=ic,
                rows=int(valid.sum()),
                pool=sl.stop - sl.start,
            )
        )
    pd.DataFrame(daily).to_csv(out / "daily_ic.csv", index=False)
    result = dict(
        id=task_id(t),
        label=label,
        model=name,
        x=xname,
        y=yname,
        start=start,
        cut=cut,
        end=end,
        group=group,
        rank_ic=float(pd.DataFrame(daily).ic.mean()),
        train_rows=len(idx),
        test_rows=len(pred),
        seconds=time.monotonic() - tic,
    )
    write_json(
        out / "receipt.json",
        dict(
            task=t,
            result=result,
            first=int(first),
            last=int(last),
            parameters=params,
            last_signal=str(c["dates"][idx].max()),
            last_known=str(c["known"][idx].max()),
            prediction_sha256=digest(out / "prediction.npy"),
            inputs_manifest_sha256=digest(P / "inputs/manifest.json"),
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
        ),
    )
    print(
        "Fit",
        task_id(t),
        f"IC {result['rank_ic']:.4f}",
        f"{result['seconds']:.1f}s",
        flush=True,
    )
    return result


def run(stage, workers=12):
    register()
    if stage == "prepare":
        prepare()
        return
    context()
    if stage == "statistics":
        with ProcessPoolExecutor(
            max_workers=6, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            list(
                pool.map(
                    statistics_one,
                    [(x, y) for x in ("raw", "rank", "z") for y in CFG["labels"]],
                )
            )
        return
    jobs = [t for t in tasks() if (t[-1] == "adaptive") == (stage == "adaptive")]
    cheap = {"ols", "ridge", "lasso", "elasticnet", *CFG["factor_baselines"]}
    jobs.sort(key=lambda t: t[1] not in cheap)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(fit_one, jobs))
    pd.DataFrame(results).to_csv(P / f"{stage}_model_results.csv", index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["prepare", "statistics", "core", "adaptive"])
    a.add_argument("--workers", type=int, default=12)
    args = a.parse_args()
    run(args.stage, args.workers)
