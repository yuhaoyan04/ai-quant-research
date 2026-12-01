"""Five expanding, explicitly purged folds; one fixed final candidate and controls."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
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
from quant_research.experiment_registry import sha256_file as sha
from quant_research.close1d_baselines import (
    load_study,
    training_targets,
    daily_slices,
    spearman_columns,
    ic_weights,
    Study,
    score_output,
)
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from quant_research.multifold_protocol import matured_mask
from fit_close1d_screened_rf import research_target
from fit_rich_factor_study import write_json
from build_close5d_sharpe_scores import ranks

CONFIG = ROOT / "config/final_multifold_v32.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
SHARED = None


def same_training_code(original, current):
    def selected(source):
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"jobs", "fit_one"}
        }

    a, b = selected(original), selected(current)
    return set(a) == {"jobs", "fit_one"} and a == b


def prepare():
    require_sealed_research_policy(CFG)
    P.mkdir(parents=True, exist_ok=True)
    fp = dict(
        config_sha256=sha(CONFIG),
        source_sha256=sha(Path(__file__)),
        protocol_source_sha256=sha(ROOT / "src/quant_research/multifold_protocol.py"),
        prepared_sha256=sha(ROOT / CFG["prepared"] / "manifest.json"),
        labels_sha256=sha(ROOT / CFG["labels"] / "manifest.json"),
    )
    if (P / "inputs/manifest.json").exists():
        m = json.loads((P / "inputs/manifest.json").read_text())
        if m["fingerprint"] != fp:
            # Immutable inputs/fit receipts may outlive repairs to post-fit I/O.
            # Accept only identical training functions and byte-identical inputs.
            original = P / "executed_fitter.py"
            assert (
                original.exists() and sha(original) == m["fingerprint"]["source_sha256"]
            )
            assert all(
                m["fingerprint"][k] == v for k, v in fp.items() if k != "source_sha256"
            )
            assert same_training_code(original.read_text(), Path(__file__).read_text())
            for name, digest in m["files"].items():
                assert sha(P / "inputs" / name) == digest
            write_json(
                P / "postfit_source_compatibility.json",
                dict(
                    executed_source_sha256=sha(original),
                    current_source_sha256=sha(Path(__file__)),
                    identical_training_functions=True,
                    identical_input_files=True,
                    reason="Post-fit date-index handling and controller completion repaired; fitted code and data unchanged",
                ),
            )
        return m
    (P / "inputs").mkdir(exist_ok=True)
    prepared = ROOT / CFG["prepared"]
    pm = json.loads((prepared / "manifest.json").read_text())
    study = load_study(prepared, pm, "rankx")
    targets = {
        h: research_target(study, pm, f"vwap{h}d", ROOT / CFG["labels"])[0]
        for h in (1, 5)
    }
    np.save(P / "inputs/rankx.npy", study.x)
    np.savez(
        P / "inputs/context.npz",
        dates=study.dates,
        y1=targets[1].y,
        y5=targets[5].y,
        known1=targets[1].known,
        known5=targets[5].known,
    )
    pq.write_table(study.keys, P / "inputs/keys.parquet", compression="zstd")
    z = load_study(prepared, pm, "zscore")
    assert z.keys.equals(study.keys)
    np.save(P / "inputs/zscore.npy", np.clip(z.x, -3, 3))
    del z
    folds = {}
    audits = []
    for year in CFG["folds"]:
        cutoff = f"{year}-01-01"
        mask = matured_mask(
            study.dates, targets[5].known, targets[5].y, cutoff
        ) & matured_mask(study.dates, targets[1].known, targets[1].y, cutoff)
        test = study.dates >= np.datetime64(cutoff)
        assert mask.any() and not (mask & test).any()
        assert_research_dates(targets[5].known[mask], end=cutoff)
        assert_research_dates(targets[1].known[mask], end=cutoff)
        np.save(P / "inputs" / f"mask_{year}.npy", mask)
        full = matured_mask(
            study.dates, targets[5].known, targets[5].y, "2025-01-01"
        ) & (study.dates < np.datetime64(cutoff))
        unpurged = (study.dates < np.datetime64(cutoff)) & np.isfinite(targets[5].y)
        excluded = unpurged & ~mask
        audits.append(
            dict(
                fold=year,
                training_rows=int(mask.sum()),
                training_days=len(np.unique(study.dates[mask])),
                last_signal=str(study.dates[mask].max()),
                last_known_5d=str(targets[5].known[mask].max()),
                last_known_1d=str(targets[1].known[mask].max()),
                purged_or_unpaired_rows=int(excluded.sum()),
                purged_signal_days=len(
                    np.unique(
                        study.dates[
                            unpurged & (targets[5].known >= np.datetime64(cutoff))
                        ]
                    )
                ),
                train_test_overlap=0,
            )
        )
        folds[str(year)] = dict(
            training_rows=int(mask.sum()),
            first=int(np.flatnonzero(test)[0]),
            test_rows=int(test.sum()),
            test_eligible_rows=int(np.isfinite(targets[5].y[test]).sum()),
            cutoff=cutoff,
        )
    pd.DataFrame(audits).to_csv(P / "purge_audit.csv", index=False)
    (P / "previous_report.md.gz").write_bytes(
        gzip.compress((ROOT / "PROJECT.md").read_bytes(), mtime=0)
    )
    files = {p.name: sha(p) for p in (P / "inputs").iterdir() if p.is_file()}
    out = dict(
        fingerprint=fp,
        created_utc=datetime.now(timezone.utc).isoformat(),
        factor_columns=pm["factor_columns"],
        folds=folds,
        files=files,
        rows=len(study.dates),
        holdout_accessed=False,
        meta={
            k: pm[k]
            for k in [
                "minimum_listing_age_days",
                "listing_notices_sha256",
                "listing_age_source_sha256",
            ]
        },
    )
    write_json(P / "inputs/manifest.json", out)
    print("Inputs ready", audits, flush=True)
    return out


def jobs():
    return [
        (year, model)
        for year in CFG["folds"]
        for model in [
            "factor",
            "ols",
            "ridge",
            "lasso",
            "elasticnet",
            "rf",
            "extratrees",
            "xgb_ref",
            "xgb_final",
            "xgb_zscore",
            "xgb_1d",
        ]
    ]


def fit_one(task):
    year, name = task
    root = P / f"fold_{year}"
    root.mkdir(exist_ok=True)
    cache = root / "fit_cache" / f"{name}.npz"
    fp = dict(inputs_sha256=sha(P / "inputs/manifest.json"), fold=year, model=name)
    if cache.with_suffix(".json").exists():
        r = json.loads(cache.with_suffix(".json").read_text())
        assert r["fingerprint"] == fp and sha(cache) == r["sha256"]
        return
    rank, zscore, ctx = SHARED
    manifest = json.loads((P / "inputs/manifest.json").read_text())
    mask = np.load(P / "inputs" / f"mask_{year}.npy")
    first = manifest["folds"][str(year)]["first"]
    dates = ctx["dates"][mask]
    y = ctx["y1" if name == "xgb_1d" else "y5"][mask]
    x = zscore if name == "xgb_zscore" else rank
    train = x[mask]
    test = x[first:]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    audit = {}
    if name == "factor":
        daily = np.vstack(
            [spearman_columns(train[d], y[d], 30) for d in daily_slices(dates)]
        )
        signed, mean, n = ic_weights(daily)
        direction = np.sign(mean) / train.shape[1]
        pred = {"direction_equal": test @ direction, "ic_weight": test @ signed}
        audit = dict(
            mean_train_ic=mean.tolist(),
            ic_days=n.tolist(),
            weights=signed.tolist(),
            directions=direction.tolist(),
        )
    else:
        target = training_targets(y, dates, "demeaned")
        base = yaml.safe_load((ROOT / CFG["reference"]).read_text())["models"]
        boost = dict(CFG["final_model"])
        boost["reg_lambda"] = 20 if name == "xgb_ref" else 100
        options = {
            "ols": lambda: LinearRegression(),
            "ridge": lambda: Ridge(alpha=0.01 * weights.sum()),
            "lasso": lambda: Lasso(
                alpha=0.00002, max_iter=3000, tol=1e-6, precompute=True
            ),
            "elasticnet": lambda: ElasticNet(
                alpha=0.00004, l1_ratio=0.5, max_iter=3000, tol=1e-6, precompute=True
            ),
            "rf": lambda: RandomForestRegressor(**base["rf"], n_jobs=12),
            "extratrees": lambda: ExtraTreesRegressor(**base["rf"], n_jobs=12),
        }
        with threadpool_limits(limits=12), warnings.catch_warnings(
            record=True
        ) as caught:
            warnings.simplefilter("always")
            model = (
                options[name]()
                if name in options
                else XGBRegressor(**boost, objective="reg:squarederror", n_jobs=12)
            )
            model.fit(train, target, sample_weight=weights)
            values = model.predict(test)
        if any("converge" in str(w.message).lower() for w in caught):
            raise ValueError(f"{year}/{name} did not converge")
        dest = root / "models" / f"{name}.joblib"
        dest.parent.mkdir(exist_ok=True)
        joblib.dump(model, dest)
        pred = {name: values.astype(float)}
        audit = dict(
            model_sha256=sha(dest),
            parameters=model.get_params(),
            warnings=[str(w.message) for w in caught],
        )
    assert all(np.isfinite(v).all() for v in pred.values())
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, **pred)
    write_json(
        cache.with_suffix(".json"), dict(fingerprint=fp, sha256=sha(cache), **audit)
    )
    print("Fit completed", year, name, flush=True)


def controller(year):
    root = P / f"fold_{year}" / "controller"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        return
    inputs = json.loads((P / "inputs/manifest.json").read_text())
    ctx = np.load(P / "inputs/context.npz")
    keys = (
        pq.ParquetFile(P / "inputs/keys.parquet")
        .read(columns=["trade_date", "security_id"])
        .to_pandas(date_as_object=False)
    )
    market = ROOT / CFG["market_context"]
    audit = json.loads((market / "reconstruction_audit.json").read_text())
    assert sha(market / "audit_context.parquet") == audit["context_sha256"]
    mm = json.loads((market / "manifest.json").read_text())
    features = mm["context_columns"]
    frame = pd.read_parquet(market / "audit_context.parquet")
    if "trade_date" in frame:
        frame = frame.set_index("trade_date")
    if frame.index.name != "trade_date":
        raise ValueError("Market context has no signal-date index")
    frame = frame[features]
    frame.index = pd.to_datetime(frame.index)
    valid = matured_mask(ctx["dates"], ctx["known5"], ctx["y5"], f"{year}-01-01")
    target = (
        pd.Series(ctx["y5"][valid], index=pd.to_datetime(ctx["dates"][valid]))
        .groupby(level=0)
        .mean()
        .reindex(frame.index)
    )
    mask = target.notna() & (frame.index < pd.Timestamp(f"{year}-01-01"))
    med = frame.loc[mask].median().fillna(0)
    filled = frame.fillna(med)
    means = filled.loc[mask].mean()
    scale = filled.loc[mask].std(ddof=0).replace(0, 1)
    x = ((filled - means) / scale).clip(-8, 8).to_numpy()
    model = Ridge(alpha=0.01 * mask.sum())
    model.fit(x[mask], target[mask])
    trainpred = model.predict(x[mask])
    lo, hi = np.quantile(trainpred, [0.25, 0.75])
    trainexp = 0.2 + 0.8 * np.clip((trainpred - lo) / max(hi - lo, 1e-8), 0, 1)
    test = frame.index >= pd.Timestamp(f"{year}-01-01")
    prediction = model.predict(x[test])
    exposure = 0.2 + 0.8 * np.clip((prediction - lo) / max(hi - lo, 1e-8), 0, 1)
    table = pd.DataFrame(
        dict(
            trade_date=frame.index[test],
            external_ridge=exposure,
            external_constant=np.full(test.sum(), trainexp.mean()),
        )
    )
    table.to_parquet(root / "exposures.parquet", index=False)
    joblib.dump(model, root / "ridge.joblib")
    write_json(
        root / "manifest.json",
        dict(
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=str(ctx["known5"][valid].max()),
            training_dates=int(mask.sum()),
            context_columns=features,
            medians=med.to_dict(),
            means=means.to_dict(),
            scales=scale.to_dict(),
            calibration={"q25": lo, "q75": hi},
            constant_exposure=float(trainexp.mean()),
            exposure={
                "path": "exposures.parquet",
                "sha256": sha(root / "exposures.parquet"),
            },
            source_context_sha256=sha(market / "audit_context.parquet"),
        ),
    )
    print("Market controller fitted", year, flush=True)


def scores(year):
    root = P / f"fold_{year}"
    out = root / "scores"
    if (out / "manifest.json").exists():
        controller(year)
        return
    inputs = json.loads((P / "inputs/manifest.json").read_text())
    ctx = np.load(P / "inputs/context.npz")
    first = inputs["folds"][str(year)]["first"]
    dates = ctx["dates"][first:]
    x = np.load(P / "inputs/rankx.npy", mmap_mode="r")
    names = inputs["factor_columns"]
    cols = [
        names.index(n)
        for n in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    risk = -x[first:, cols].mean(axis=1)
    pred = {}
    for model in [
        "factor",
        "ols",
        "ridge",
        "lasso",
        "elasticnet",
        "rf",
        "extratrees",
        "xgb_ref",
        "xgb_final",
        "xgb_zscore",
        "xgb_1d",
    ]:
        path = root / "fit_cache" / f"{model}.npz"
        m = json.loads(path.with_suffix(".json").read_text())
        assert sha(path) == m["sha256"]
        with np.load(path) as a:
            pred.update({k: a[k] for k in a.files})
    final = {n: ranks(v, dates) + 0.65 * risk for n, v in pred.items()}
    final["pure_prediction"] = pred["xgb_final"]
    keys = pq.ParquetFile(P / "inputs/keys.parquet").read().slice(first)
    study = Study(
        np.empty((len(keys), 0)),
        ctx["y5"][first:],
        dates,
        ctx["known5"][first:],
        keys,
        {},
    )
    out.mkdir(exist_ok=True)
    spec = inputs["folds"][str(year)]
    receipt = score_output(
        out,
        Path("fitted"),
        final,
        study,
        0,
        dict(rows=spec["test_rows"], eligible_rows=spec["test_eligible_rows"]),
        30,
    )
    write_json(
        out / "manifest.json",
        dict(
            **inputs["meta"],
            **receipt,
            strategies={f"fold{year}_{n}": n + "_score" for n in final},
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            fold=year,
            inputs_sha256=sha(P / "inputs/manifest.json"),
        ),
    )
    controller(year)
    print("Fold scores ready", year, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase", choices=["prepare", "fit", "scores", "all"], default="all"
    )
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    prepare()
    if a.phase in ["fit", "all"]:
        ctx = dict(np.load(P / "inputs/context.npz"))
        SHARED = (
            np.load(P / "inputs/rankx.npy"),
            np.load(P / "inputs/zscore.npy"),
            ctx,
        )
        with ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            list(pool.map(fit_one, jobs()))
    if a.phase in ["scores", "all"]:
        for year in CFG["folds"]:
            scores(year)
