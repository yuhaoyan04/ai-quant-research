"""One-change-at-a-time X/Y controls on the frozen, research-only panel.

These are signal diagnostics, not a replacement for audited trading accounts.
Existing action/status caveats remain; no reserved-period arrays are opened.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from quant_research.ingest import ROOT
from quant_research.close1d_preprocessing import impute_screened_day, transform_day
from quant_research.close1d_baselines import daily_slices, training_targets
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_report_review_v46/preprocessing"
OLD = ROOT / "data/processed/a_share_final_multifold_v32"
RECIPES = ["reference", "x_raw_train_scale", "x_zscore", "y_raw", "y_rank", "y_zscore"]
FOLDS = [2020, 2021, 2022, 2023, 2024]


def y_transform(y, dates, recipe):
    if recipe == "y_raw":
        return y.copy()
    if recipe == "y_rank":
        return training_targets(y, dates, "rank")
    if recipe == "y_zscore":
        out = y.copy()
        for sl in daily_slices(dates):
            v = y[sl]
            out[sl] = np.clip((v - v.mean()) / max(v.std(), 1e-12), -3, 3)
        return out
    return training_targets(y, dates, "demeaned")


def prepare():
    P.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OLD / "inputs/manifest.json").read_text())
    ctx = np.load(OLD / "inputs/context.npz")
    assert ctx["dates"].max() < np.datetime64("2025-01-01")
    protocol = dict(
        recipes=RECIPES,
        models=["ridge", "xgb"],
        folds=FOLDS,
        input_manifest_sha256=digest(OLD / "inputs/manifest.json"),
        source_sha256=digest(Path(__file__)),
        holdout_accessed=False,
        evaluation="Daily raw-prediction Spearman IC versus raw forward 5d returns; common finite label mask. No cost/NAV claims.",
        scope="Frozen v32 panel; newly found corporate action/status issues are not repaired by these diagnostics.",
        transforms="Only training labels transformed. Raw X uses training date-equal standardization. Zscore X clipped +/-3. All other recipes use median-filled RankX.",
        selection="Predeclared paired controls, no parameter search; descriptive overlapping periods, not independent validation.",
    )
    receipt = P / "protocol.json"
    if receipt.exists():
        assert json.loads(receipt.read_text()) == protocol
    else:
        write_json(receipt, protocol)
    rawfile = P / "raw_imputed.npy"
    if (P / "raw_manifest.json").exists():
        r = json.loads((P / "raw_manifest.json").read_text())
        assert digest(rawfile) == r["sha256"]
        return
    keys = pd.read_parquet(OLD / "inputs/keys.parquet")
    keys.trade_date = pd.to_datetime(keys.trade_date)
    keys["_order"] = np.arange(len(keys))
    names = manifest["factor_columns"]
    out = np.lib.format.open_memmap(
        rawfile, mode="w+", dtype="float64", shape=(len(keys), len(names))
    )
    rank = np.load(OLD / "inputs/rankx.npy", mmap_mode="r")
    maxerr, missing, sources = 0.0, 0, {}
    for year in range(2010, 2025):
        k = keys.loc[keys.trade_date.dt.year.eq(year)]
        path = (
            ROOT
            / f"data/processed/a_share_repaired_research_v24/daily/year={year}/data.parquet"
        )
        f = pd.read_parquet(
            path,
            columns=["security_id", "trade_date", "canonical_security_day", *names],
        )
        f = f.loc[f.canonical_security_day].drop(columns="canonical_security_day")
        f.trade_date = pd.to_datetime(f.trade_date)
        m = k.merge(
            f,
            on=["security_id", "trade_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
            sort=False,
        )
        assert m["_merge"].eq("both").all()
        m = m.sort_values("_order")
        values = m[names].to_numpy(copy=True)
        missing += int(np.isnan(values).sum())
        assert not np.isinf(
            values
        ).any(), "Raw controls require explicit infinity handling"
        for sl in daily_slices(m.trade_date.to_numpy()):
            v = values[sl]
            impute_screened_day(v)
            ranks, _ = transform_day(v)
            ix = m["_order"].to_numpy()[sl]
            maxerr = max(maxerr, float(np.max(np.abs(ranks - rank[ix]))))
            np.testing.assert_allclose(ranks, rank[ix], atol=1e-12, rtol=0)
        out[m["_order"].to_numpy()] = values
        sources[str(path.relative_to(ROOT))] = digest(path)
        print("raw inputs", year, len(k), flush=True)
    out.flush()
    write_json(
        P / "raw_manifest.json",
        dict(
            sha256=digest(rawfile),
            rank_reconstruction_max_error=maxerr,
            missing_filled=missing,
            source_sha256=sources,
            rows=len(keys),
            columns=names,
        ),
    )


def evaluate(dates, y, pred):
    rows = []
    for sl in daily_slices(dates):
        a, b = pred[sl], y[sl]
        good = np.isfinite(a) & np.isfinite(b)
        if good.sum() < 30:
            continue
        a, b = a[good], b[good]
        ra, rb = rankdata(a), rankdata(b)
        ic = np.corrcoef(ra, rb)[0, 1] if np.ptp(ra) else 0.0
        low, high = np.quantile(a, [0.1, 0.9])
        rows.append(
            dict(
                trade_date=str(dates[sl.start])[:10],
                rank_ic=float(ic),
                top_decile_mean=float(b[a >= high].mean()),
                bottom_decile_mean=float(b[a <= low].mean()),
                eligible=int(good.sum()),
            )
        )
    return pd.DataFrame(rows)


def one(task):
    year, modelname, recipe = task
    dest = P / f"{year}__{modelname}__{recipe}"
    if (dest / "receipt.json").exists():
        r = json.loads((dest / "receipt.json").read_text())
        assert r["protocol_sha256"] == digest(P / "protocol.json")
        assert digest(dest / "daily.csv") == r["daily_sha256"]
        return r["summary"]
    dest.mkdir(exist_ok=True)
    manifest = json.loads((OLD / "inputs/manifest.json").read_text())
    ctx = np.load(OLD / "inputs/context.npz")
    first = manifest["folds"][str(year)]["first"]
    mask = np.load(OLD / "inputs" / f"mask_{year}.npy")
    assert (ctx["known5"][mask] < np.datetime64(f"{year}-01-01")).all()
    assert (ctx["dates"][mask] < np.datetime64(f"{year}-01-01")).all()
    oldname = "xgb_final" if modelname == "xgb" else modelname
    reuse = recipe == "reference" or (recipe == "x_zscore" and modelname == "xgb")
    fit_warnings = []
    if reuse:
        oldname = "xgb_zscore" if recipe == "x_zscore" else oldname
        cache = OLD / f"fold_{year}/fit_cache/{oldname}.npz"
        r = json.loads(cache.with_suffix(".json").read_text())
        assert digest(cache) == r["sha256"]
        assert r["fingerprint"]["inputs_sha256"] == digest(OLD / "inputs/manifest.json")
        pred = np.load(cache)[oldname]
        params = r["parameters"]
        provenance = dict(
            reused_prediction_sha256=digest(cache),
            receipt_sha256=digest(cache.with_suffix(".json")),
        )
    else:
        name = "zscore.npy" if recipe == "x_zscore" else "rankx.npy"
        path = (
            P / "raw_imputed.npy"
            if recipe == "x_raw_train_scale"
            else OLD / "inputs" / name
        )
        x = np.load(path, mmap_mode="r")
        train, test = x[mask], x[first:]
        dates = ctx["dates"][mask]
        _, counts = np.unique(dates, return_counts=True)
        weights = np.repeat(len(dates) / (len(counts) * counts), counts)
        y = y_transform(ctx["y5"][mask], dates, recipe)
        with threadpool_limits(limits=8), warnings.catch_warnings(
            record=True
        ) as caught:
            if recipe == "x_raw_train_scale":
                scaler = StandardScaler().fit(train, sample_weight=weights)
                train, test = scaler.transform(train), scaler.transform(test)
                write_json(
                    dest / "training_scale.json",
                    dict(
                        mean=scaler.mean_.tolist(),
                        scale=scaler.scale_.tolist(),
                        last_training_date=str(dates.max()),
                    ),
                )
            if modelname == "ridge":
                model = Ridge(alpha=0.01 * weights.sum())
            else:
                model = XGBRegressor(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.035,
                    min_child_weight=256,
                    subsample=0.75,
                    colsample_bytree=0.8,
                    reg_lambda=100,
                    tree_method="hist",
                    max_bin=128,
                    random_state=42,
                    objective="reg:squarederror",
                    n_jobs=8,
                )
            model.fit(train, y, sample_weight=weights)
            pred = model.predict(test).astype(float)
            params = model.get_params()
            fit_warnings = [str(w.message) for w in caught]
        assert not any("converge" in w.lower() for w in fit_warnings)
        provenance = dict(input_sha256=digest(path))
    assert np.isfinite(pred).all() and len(pred) == len(ctx["dates"]) - first
    daily = evaluate(ctx["dates"][first:], ctx["y5"][first:], pred)
    daily.to_csv(dest / "daily.csv", index=False)
    summary = dict(
        fold=year,
        model=modelname,
        recipe=recipe,
        days=len(daily),
        mean_rank_ic=float(daily.rank_ic.mean()),
        mean_top_decile_5d=float(daily.top_decile_mean.mean()),
        mean_bottom_decile_5d=float(daily.bottom_decile_mean.mean()),
        reused=reuse,
    )
    write_json(
        dest / "receipt.json",
        dict(
            summary=summary,
            protocol_sha256=digest(P / "protocol.json"),
            parameters=params,
            provenance=provenance,
            warnings=fit_warnings,
            last_label_known=str(ctx["known5"][mask].max()),
            training_rows=int(mask.sum()),
            daily_sha256=digest(dest / "daily.csv"),
            holdout_accessed=False,
        ),
    )
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare()
    tasks = [(y, m, r) for y in FOLDS for m in ["ridge", "xgb"] for r in RECIPES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, tasks))
    frame = pd.DataFrame(rows)
    frame.to_csv(P / "fold_results.csv", index=False)
    stats = (
        frame.groupby(["model", "recipe"])
        .mean_rank_ic.agg(["median", "min", "max"])
        .reset_index()
    )
    stats.to_csv(P / "summary.csv", index=False)
    print(stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
