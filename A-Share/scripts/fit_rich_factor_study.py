"""Matched 61/93/261/220 factor comparison. Disk checkpoints, sealed outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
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
from quant_research.factor_pool_selection import read_pool_year
from quant_research.feature_expansion import cross_section
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks

CONFIG = ROOT / "config/rich_factor_study_v30.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
OLD = ROOT / "data/processed/a_share_platform_study_v28"
METHODS = CFG["methods"]
MATRICES = None


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def prepare_year(year):
    out = P / "inputs" / f"{year}.npy"
    receipt = out.with_suffix(".json")
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert sha(out) == r["sha256"]
        return r
    frame = read_pool_year(ROOT / CFG["features"], year)
    pm = json.loads((ROOT / CFG["prepared"] / "manifest.json").read_text())
    fm = json.loads((ROOT / CFG["features"] / "manifest.json").read_text())
    names = fm["factor_columns"]
    info = pm["partitions"][str(year)]["files"]["rankx"]
    path = ROOT / CFG["prepared"] / info["path"]
    assert sha(path) == info["sha256"]
    original = pq.ParquetFile(path).read()
    keys = ["security_id", "trade_date", "instrument_id", "available_date"]
    # Pandas join preserves the canonical prepared row order; reject any universe difference.
    k = original.select(keys).to_pandas(date_as_object=False)
    for c in ("trade_date", "available_date"):
        frame[c] = pd.to_datetime(frame[c])
    frame = k.merge(frame, on=keys, how="left", validate="one_to_one", indicator=True)
    assert len(frame) == len(original) and frame["_merge"].eq("both").all()
    assert frame.research_eligible.all()
    raw = frame[names].to_numpy(dtype=float)
    result = np.empty_like(raw)
    for day in daily_slices(k.trade_date.to_numpy()):
        result[day] = cross_section(raw[day], "rankx")
    old = np.column_stack([original[n].to_numpy() for n in pm["factor_columns"]])
    assert names[:61] == pm["factor_columns"] and np.array_equal(
        result[:, :61], old
    ), "Baseline preprocessing changed"
    prior_root = ROOT / "data/processed/a_share_feature_expansion_v28"
    prior_m = json.loads((prior_root / "manifest.json").read_text())
    prior_p = prior_m["partitions"][str(year)]
    assert sha(prior_root / prior_p["path"]) == prior_p["sha256"]
    prior = (
        pq.ParquetFile(prior_root / prior_p["path"])
        .read()
        .to_pandas(date_as_object=False)
    )
    assert prior[["security_id", "trade_date"]].equals(k[["security_id", "trade_date"]])
    from quant_research.feature_expansion import NAMES

    assert names[61:93] == NAMES
    prior_values = prior[NAMES].to_numpy()
    for day in daily_slices(k.trade_date.to_numpy()):
        assert np.array_equal(
            result[day, 61:93], cross_section(prior_values[day], "rankx")
        ), "Previous93 preprocessing changed"
    assert np.isfinite(result).all()
    np.save(out, result)
    r = dict(
        year=year,
        rows=len(result),
        sha256=sha(out),
        original_61_rankx_exact=True,
        original_93_rankx_exact=True,
        source_sha256=fm["partitions"][str(year)]["sha256"],
        prepared_sha256=info["sha256"],
    )
    write_json(receipt, r)
    print("Prepared", year, flush=True)
    return r


def prepare(workers):
    require_sealed_research_policy(CFG)
    P.mkdir(parents=True, exist_ok=True)
    protocol = P / "preregistration.json"
    spec = {
        "config_sha256": sha(CONFIG),
        "runner_sha256": sha(Path(__file__)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_accessed": False,
    }
    if protocol.exists():
        old = json.loads(protocol.read_text())
        assert (
            old["config_sha256"] == spec["config_sha256"]
            and old["runner_sha256"] == spec["runner_sha256"]
        )
    else:
        write_json(protocol, spec)
    if (P / "inputs/manifest.json").exists():
        return
    (P / "inputs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(prepare_year, range(2010, 2025)))
    root = ROOT / CFG["prepared"]
    pm = json.loads((root / "manifest.json").read_text())
    study = load_study(root, pm, "rankx")
    targets = {}
    adapted = None
    for h in (1, 5, 10):
        targets[h], a = research_target(study, pm, f"vwap{h}d", ROOT / CFG["labels"])
        if h == 5:
            adapted = a
    original, _ = research_target(study, pm, "vwap5d")
    mask = original.masks["2020"].copy()
    for target in targets.values():
        mask &= target.masks["2020"]
    first = int(np.searchsorted(study.dates, np.datetime64("2020-01-01")))
    assert mask.sum() == 5821641 and len(np.unique(study.dates[mask])) == 2411
    old = json.loads((OLD / "protocol.json").read_text())
    assert old["prepared_sha256"] == sha(root / "manifest.json") and old[
        "labels_sha256"
    ] == sha(ROOT / CFG["labels"] / "manifest.json")
    assert old["last_known"] == {
        str(h): str(t.known[mask].max()) for h, t in targets.items()
    }
    names = json.loads((ROOT / CFG["features"] / "manifest.json").read_text())[
        "factor_columns"
    ]
    train = np.lib.format.open_memmap(
        P / "inputs/train.npy",
        mode="w+",
        dtype="float64",
        shape=(int(mask.sum()), len(names)),
    )
    test = np.lib.format.open_memmap(
        P / "inputs/test.npy",
        mode="w+",
        dtype="float64",
        shape=(len(study.dates) - first, len(names)),
    )
    cursor = tc = vc = 0
    for part in parts:
        block = np.load(P / "inputs" / f"{part['year']}.npy", mmap_mode="r")
        n = len(block)
        take = mask[cursor : cursor + n]
        train[tc : tc + take.sum()] = block[take]
        tc += int(take.sum())
        if cursor + n > first:
            b = block[max(0, first - cursor) :]
            test[vc : vc + len(b)] = b
            vc += len(b)
        cursor += n
    train.flush()
    test.flush()
    assert tc == len(train) and vc == len(test)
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
    np.savez(
        P / "inputs/context.npz",
        y=targets[5].y[mask],
        dates=study.dates[mask],
        test_dates=study.dates[first:],
        risk=risk,
    )
    table = (
        study.keys.slice(first)
        .append_column("y", pa.array(targets[5].y[first:]))
        .append_column("known", pa.array(targets[5].known[first:]))
    )
    pq.write_table(table, P / "inputs/test_keys.parquet", compression="zstd")
    selection = yaml.safe_load((ROOT / CFG["selection"]).read_text())
    assert (
        selection["uses_outcomes"] is False
        and selection["fit_end_exclusive"] == "2020-01-01"
    )
    pools = {
        "base": names[:61],
        "pool": names[:93],
        "full": names,
        "pruned": selection["selected"],
    }
    hashes = {
        n: sha(P / "inputs" / n)
        for n in ("train.npy", "test.npy", "context.npz", "test_keys.parquet")
    }
    write_json(
        P / "inputs/manifest.json",
        dict(
            config_sha256=sha(CONFIG),
            factor_manifest_sha256=sha(ROOT / CFG["features"] / "manifest.json"),
            selection_sha256=sha(ROOT / CFG["selection"]),
            partitions=parts,
            training_rows=tc,
            test_rows=vc,
            training_dates=2411,
            pools=pools,
            files=hashes,
            expected_test=adapted["folds"]["2020"]["test"],
            old_protocol_sha256=sha(OLD / "protocol.json"),
            holdout_accessed=False,
            first93_receipt="v29 independently verified inherited raw values, original61 exact ranks checked on every row",
        ),
    )
    print("Prepared matched matrices", tc, vc, flush=True)


def recipes():
    return [
        {"name": f"{p}_{m}", "feature": p, "model": m}
        for p in ("full", "pruned")
        for m in (
            "factor",
            "ols",
            "ridge",
            "lasso",
            "elasticnet",
            "rf",
            "extratrees",
            "xgboost",
        )
    ]


def fit_one(job):
    manifest = json.loads((P / "inputs/manifest.json").read_text())
    path = P / "fit_cache" / f"{job['name']}.npz"
    receipt = path.with_suffix(".json")
    fp = {
        "inputs_sha256": sha(P / "inputs/manifest.json"),
        "preregistration_sha256": sha(P / "preregistration.json"),
        "recipe": job,
    }
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert r["fingerprint"] == fp and sha(path) == r["sha256"]
        return job["name"]
    names = manifest["pools"]["full"]
    cols = [names.index(n) for n in manifest["pools"][job["feature"]]]
    # Independent subprocesses map disk caches; no repeated raw preprocessing.
    train, test = MATRICES
    x = np.ascontiguousarray(train[:, cols])
    v = np.ascontiguousarray(test[:, cols])
    with np.load(P / "inputs/context.npz") as z:
        y = z["y"]
        dates = z["dates"]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    modelname = job["model"]
    audit = {}
    if modelname == "factor":
        daily = np.vstack(
            [spearman_columns(x[d], y[d], 30) for d in daily_slices(dates)]
        )
        signed, mean, n = ic_weights(daily)
        direction = np.sign(mean) / len(cols)
        preds = {
            job["feature"] + "_direction_equal": v @ direction,
            job["feature"] + "_ic_weight": v @ signed,
        }
        audit = dict(
            mean_train_ic=mean.tolist(),
            ic_days=n.tolist(),
            factor_columns=manifest["pools"][job["feature"]],
            weights=signed.tolist(),
            directions=direction.tolist(),
        )
    else:
        y = training_targets(y, dates, "demeaned")
        cfg = yaml.safe_load((ROOT / CFG["reference"]).read_text())["models"]
        options = {
            "ols": lambda: LinearRegression(),
            "ridge": lambda: Ridge(alpha=0.01 * weights.sum()),
            "lasso": lambda: Lasso(
                alpha=0.00002, precompute=True, max_iter=3000, tol=1e-6
            ),
            "elasticnet": lambda: ElasticNet(
                alpha=0.00004, l1_ratio=0.5, precompute=True, max_iter=3000, tol=1e-6
            ),
            "rf": lambda: RandomForestRegressor(**cfg["rf"], n_jobs=16),
            "extratrees": lambda: ExtraTreesRegressor(**cfg["rf"], n_jobs=16),
            "xgboost": lambda: XGBRegressor(
                **cfg["xgboost"], objective="reg:squarederror", n_jobs=16
            ),
        }
        with threadpool_limits(limits=16), warnings.catch_warnings(
            record=True
        ) as caught:
            warnings.simplefilter("always")
            model = options[modelname]()
            model.fit(x, y, sample_weight=weights)
            pred = model.predict(v)
        if any("converge" in str(w.message).lower() for w in caught):
            raise ValueError(f"{job['name']} did not converge")
        dest = P / "models" / f"{job['name']}.joblib"
        dest.parent.mkdir(exist_ok=True)
        joblib.dump(model, dest)
        preds = {job["name"]: pred.astype(float)}
        audit = dict(
            model_sha256=sha(dest),
            parameters=model.get_params(),
            warnings=[str(w.message) for w in caught],
        )
    assert all(np.isfinite(p).all() for p in preds.values())
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **preds)
    write_json(receipt, dict(fingerprint=fp, sha256=sha(path), **audit))
    print("Fit finished", job["name"], flush=True)
    return job["name"]


def predictions():
    out = {}
    for feature in ("base", "pool", "full", "pruned"):
        root = OLD if feature in ("base", "pool") else P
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
            path = root / "fit_cache" / f"{feature}_{model}.npz"
            m = json.loads(path.with_suffix(".json").read_text())
            assert sha(path) == m["sha256"]
            if root == OLD:
                protocol = json.loads((OLD / "protocol.json").read_text())
                assert all(
                    protocol[k] == v
                    for k, v in m["fingerprint"].items()
                    if k != "recipe"
                )
            with np.load(path) as z:
                out.update({k: z[k] for k in z.files})
    dates = np.load(P / "inputs/context.npz")["test_dates"]
    for f in ("base", "pool", "full", "pruned"):
        groups = {
            "linear": ["ols", "ridge", "lasso", "elasticnet"],
            "bagging": ["rf", "extratrees"],
            "boosting": ["xgboost"],
        }
        parts = {
            g: np.mean([ranks(out[f"{f}_{m}"], dates) for m in ms], axis=0)
            for g, ms in groups.items()
        }
        out.update({f"{f}_ensemble_{g}": v for g, v in parts.items()})
        out[f"{f}_ensemble_balanced"] = np.mean(list(parts.values()), axis=0)
    return out


def export_scores(names, output):
    if (output / "manifest.json").exists():
        return
    # Limit resident prediction memory to requested models; all raw caches are immutable.
    pred = predictions()
    ctx = np.load(P / "inputs/context.npz")
    dates = ctx["test_dates"]
    risk = ctx["risk"]
    table = pq.ParquetFile(P / "inputs/test_keys.parquet").read().drop(["y", "known"])
    for name in names:
        table = table.append_column(
            name + "_score", pa.array(ranks(pred[name], dates) + 0.65 * risk)
        )
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output / "scores.parquet", compression="zstd")
    pm = json.loads((ROOT / CFG["prepared"] / "manifest.json").read_text())
    m = {
        k: pm[k]
        for k in (
            "minimum_listing_age_days",
            "listing_notices_sha256",
            "listing_age_source_sha256",
        )
    }
    write_json(
        output / "manifest.json",
        dict(
            **m,
            holdout_accessed=False,
            outcomes_read=False,
            scores={"path": "scores.parquet", "sha256": sha(output / "scores.parquet")},
            strategies={f"rankx_rich_{n}": n + "_score" for n in names},
            inputs_sha256=sha(P / "inputs/manifest.json"),
        ),
    )


def finish():
    dest = P / "scores"
    if (dest / "manifest.json").exists():
        return
    m = json.loads((P / "inputs/manifest.json").read_text())
    t = pq.ParquetFile(P / "inputs/test_keys.parquet").read()
    dates = t["trade_date"].to_numpy()
    assert_research_dates(dates)
    ctx = np.load(P / "inputs/context.npz")
    pred = predictions()
    scores = {n: ranks(p, dates) + 0.65 * ctx["risk"] for n, p in pred.items()}
    study = Study(
        np.empty((len(t), 0)),
        t["y"].to_numpy(),
        dates,
        t["known"].to_numpy(),
        t.drop(["y", "known"]),
        {},
    )
    dest.mkdir(parents=True, exist_ok=True)
    receipt = score_output(
        dest, Path("fitted"), scores, study, 0, m["expected_test"], 30
    )
    pm = json.loads((ROOT / CFG["prepared"] / "manifest.json").read_text())
    meta = {
        k: pm[k]
        for k in (
            "minimum_listing_age_days",
            "listing_notices_sha256",
            "listing_age_source_sha256",
        )
    }
    write_json(
        dest / "manifest.json",
        dict(
            **meta,
            **receipt,
            holdout_accessed=False,
            strategies={f"rankx_rich_{n}": n + "_score" for n in scores},
            inputs_sha256=sha(P / "inputs/manifest.json"),
            research_end_exclusive="2025-01-01",
        ),
    )
    print("Scores complete", len(scores), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase", choices=["prepare", "fit", "scores", "all"], default="all"
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.phase in ("prepare", "all"):
        prepare(a.workers)
    if a.phase in ("fit", "all"):
        # Read sequentially once, then fork shared read-only RAM. mmap page faults on
        # this backing filesystem are much slower than ordinary sequential reads.
        MATRICES = (np.load(P / "inputs/train.npy"), np.load(P / "inputs/test.npy"))
        with ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            list(pool.map(fit_one, recipes()))
    if a.phase in ("scores", "all"):
        finish()
