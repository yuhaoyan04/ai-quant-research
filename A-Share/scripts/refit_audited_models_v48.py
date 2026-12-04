"""Fresh fixed-parameter Ridge/XGB fits on the audited research data only."""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
import yaml
from quant_research.ingest import ROOT
from quant_research.close1d_preprocessing import (
    screen_signal_rows,
    impute_screened_day,
    transform_day,
)
from quant_research.close1d_baselines import daily_slices, training_targets
from quant_research.multifold_protocol import matured_mask
from quant_research.listing_status import read_listing_notices, restrictions_at
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / os.environ.get(
    "AUDITED_RESEARCH_ROOT", "data/processed/a_share_audited_research_v48"
)
M = P / "models"
FOLDS = [2020, 2021, 2022, 2023, 2024]


def prepare():
    acceptance = json.loads((P / "acceptance.json").read_text())
    assert acceptance["research_dataset_passed"] and not acceptance["holdout_accessed"]
    M.mkdir(exist_ok=True)
    if (M / "inputs/manifest.json").exists():
        m = json.loads((M / "inputs/manifest.json").read_text())
        assert m["source_manifest_sha256"] == digest(P / "manifest.json")
        return m
    names = yaml.safe_load((ROOT / "config/final_factor_columns_v32.yaml").read_text())[
        "factor_columns"
    ]
    notices = read_listing_notices(
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        pd.Timestamp("2024-12-31").date(),
    )
    coverage = pd.read_parquet(
        ROOT / "data/a_share_full/instrument_coverage.parquet",
        columns=["instrument_id", "first_trade_date"],
        filters=[("first_trade_date", "<", "2025-01-01")],
    )
    first = pd.to_datetime(coverage.set_index("instrument_id").first_trade_date)
    kept = []
    screening = []
    for year in range(2010, 2025):
        f = pd.read_parquet(P / f"daily/year={year}/data.parquet")
        available = pd.to_datetime(f.available_date).dt.date
        blocked = {
            day: restrictions_at(notices, day).no_buy
            for day in available.unique()
            if day < pd.Timestamp("2025-01-01").date()
        }
        keep, audit = screen_signal_rows(
            pa.Table.from_pandas(f),
            blocked,
            pd.Timestamp("2025-01-01").date(),
            require_signal_trade=True,
            first_trade_dates=first,
            minimum_listing_age_days=30,
        )
        kept.append(f.loc[keep].copy())
        screening.append(dict(year=year, **audit))
    n = sum(len(f) for f in kept)
    dest = M / "inputs"
    dest.mkdir(exist_ok=True)
    x = np.lib.format.open_memmap(
        dest / "rankx.npy", mode="w+", dtype="float64", shape=(n, len(names))
    )
    keys = []
    offset = 0
    nan_count = 0
    inf_count = 0
    for f in kept:
        f = f.sort_values(["trade_date", "security_id"])
        v = f[names].to_numpy(copy=True)
        nan_count += int(np.isnan(v).sum())
        inf_count += int(np.isinf(v).sum())
        for sl in daily_slices(f.trade_date.to_numpy()):
            impute_screened_day(v[sl])
            r, _ = transform_day(v[sl])
            x[offset + sl.start : offset + sl.stop] = r
        keys.append(
            f[
                [
                    "security_id",
                    "instrument_id",
                    "trade_date",
                    "available_date",
                    "vwap1d",
                    "vwap5d",
                    "label1d_known_date",
                    "label5d_known_date",
                ]
            ]
        )
        offset += len(f)
    x.flush()
    k = pd.concat(keys, ignore_index=True)
    assert (
        k.trade_date.max() < pd.Timestamp("2025-01-01")
        and not k.duplicated(["security_id", "trade_date"]).any()
    )
    k.to_parquet(dest / "keys.parquet", index=False)
    np.savez(
        dest / "context.npz",
        dates=k.trade_date.to_numpy(),
        y1=k.vwap1d.to_numpy(),
        y5=k.vwap5d.to_numpy(),
        known1=k.label1d_known_date.to_numpy(),
        known5=k.label5d_known_date.to_numpy(),
    )
    audits = []
    folds = {}
    for year in FOLDS:
        cutoff = f"{year}-01-01"
        mask = matured_mask(
            k.trade_date.to_numpy(),
            k.label5d_known_date.to_numpy(),
            k.vwap5d.to_numpy(),
            cutoff,
        ) & matured_mask(
            k.trade_date.to_numpy(),
            k.label1d_known_date.to_numpy(),
            k.vwap1d.to_numpy(),
            cutoff,
        )
        np.save(dest / f"mask_{year}.npy", mask)
        ix = int(np.searchsorted(k.trade_date.to_numpy(), np.datetime64(cutoff)))
        folds[str(year)] = dict(
            first=ix,
            training_rows=int(mask.sum()),
            last_signal=str(k.loc[mask, "trade_date"].max()),
            last_known=str(k.loc[mask, "label5d_known_date"].max()),
        )
        assert k.loc[mask, "label5d_known_date"].lt(cutoff).all()
        audits.append(dict(fold=year, **folds[str(year)]))
    pd.DataFrame(audits).to_csv(M / "purge_audit.csv", index=False)
    pd.DataFrame(screening).to_csv(M / "screening.csv", index=False)
    manifest = dict(
        rows=n,
        factor_columns=names,
        folds=folds,
        source_manifest_sha256=digest(P / "manifest.json"),
        missing_filled=nan_count,
        infinities_preserved_before_rank=inf_count,
        holdout_accessed=False,
        source_sha256=digest(Path(__file__)),
        parameters="Same frozen v32 fixed parameters; no search; date-equal weighted median-centered 5d VWAP target",
    )
    write_json(dest / "manifest.json", manifest)
    return manifest


def one(task):
    year, name = task
    m = json.loads((M / "inputs/manifest.json").read_text())
    folder = M / f"fold_{year}"
    folder.mkdir(exist_ok=True)
    receipt = folder / f"{name}.json"
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert r["inputs_sha256"] == digest(M / "inputs/manifest.json")
        return
    x = np.load(M / "inputs/rankx.npy", mmap_mode="r")
    ctx = np.load(M / "inputs/context.npz")
    mask = np.load(M / f"inputs/mask_{year}.npy")
    first = m["folds"][str(year)]["first"]
    dates = ctx["dates"][mask]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    y = training_targets(ctx["y5"][mask], dates, "demeaned")
    with threadpool_limits(limits=12):
        model = (
            Ridge(alpha=0.01 * weights.sum())
            if name == "ridge"
            else XGBRegressor(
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
                n_jobs=12,
            )
        )
        model.fit(x[mask], y, sample_weight=weights)
        pred = model.predict(x[first:]).astype(float)
    assert np.isfinite(pred).all()
    np.save(folder / f"{name}.npy", pred)
    joblib.dump(model, folder / f"{name}.joblib")
    risk_columns = [
        m["factor_columns"].index(c)
        for c in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    risk = x[first:, risk_columns].mean(axis=1)
    scores = np.empty(len(pred))
    daily = []
    for sl in daily_slices(ctx["dates"][first:]):
        a = pred[sl]
        r = 2 * (rankdata(a, method="average") - 1) / max(1, len(a) - 1) - 1
        scores[sl] = r - 0.65 * risk[sl]
        b = ctx["y5"][first:][sl]
        valid = np.isfinite(b)
        if valid.sum() < 30:
            continue
        raw = np.corrcoef(rankdata(a[valid]), rankdata(b[valid]))[0, 1]
        final = np.corrcoef(rankdata(scores[sl][valid]), rankdata(b[valid]))[0, 1]
        daily.append(
            dict(
                trade_date=str(ctx["dates"][first:][sl.start])[:10],
                raw_ic=float(raw),
                score_ic=float(final),
            )
        )
    np.save(folder / f"{name}_scores.npy", scores)
    pd.DataFrame(daily).to_csv(folder / f"{name}_daily_ic.csv", index=False)
    write_json(
        receipt,
        dict(
            fold=year,
            model=name,
            parameters=model.get_params(),
            inputs_sha256=digest(M / "inputs/manifest.json"),
            prediction_sha256=digest(folder / f"{name}.npy"),
            scores_sha256=digest(folder / f"{name}_scores.npy"),
            last_label_known=m["folds"][str(year)]["last_known"],
            holdout_accessed=False,
        ),
    )
    print("New model fitted", year, name, flush=True)


def run():
    prepare()
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, [(y, m) for y in FOLDS for m in ["ridge", "xgb"]]))


if __name__ == "__main__":
    run()
