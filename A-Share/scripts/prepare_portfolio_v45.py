"""Prepare historical liquidity and pre-2020 OOF signal persistence, never outcomes."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from quant_research.model_ensemble import daily_rank
from fit_rich_factor_study import write_json
import yaml

CFG = yaml.safe_load((ROOT / "config/portfolio_decisions_v45.yaml").read_text())
P = ROOT / CFG["output"]


def liquidity(label):
    folder = P / "inputs" / label
    manifest = folder / "manifest.json"
    if manifest.exists():
        verify_cached_bundle(folder, json.loads(manifest.read_text()))
        return
    source = ROOT / f"data/processed/a_share_invested_budget_v39/{label}/market"
    sm = json.loads((source / "manifest.json").read_text())
    checked_file(source / "market.parquet", sm["files"]["market.parquet"])
    f = pd.read_parquet(
        source / "market.parquet",
        columns=["security_id", "trade_date", "shares", "trades_valid"],
    )
    f.trade_date = pd.to_datetime(f.trade_date)
    if f.trade_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Reserved liquidity observation")
    f = f.sort_values(["security_id", "trade_date"], kind="stable")
    f["v"] = f.shares.where(f.trades_valid & f.shares.ge(0), 0).fillna(0)
    group = f.groupby("security_id", sort=False)
    out = f[["security_id", "trade_date"]].copy()
    window = CFG["portfolio"]["forecast_window"]
    minimum = CFG["portfolio"]["min_forecast_observations"]
    out["forecast_mean"] = group.v.transform(
        lambda x: x.shift(1).rolling(window, min_periods=minimum).mean()
    )
    out["forecast_low"] = group.v.transform(
        lambda x: x.shift(1)
        .rolling(window, min_periods=minimum)
        .quantile(CFG["portfolio"]["forecast_quantile"])
    )
    out["forecast_source"] = group.trade_date.shift(1)
    if not (out.forecast_source.isna() | out.forecast_source.lt(out.trade_date)).all():
        raise ValueError("Future window in forecast")
    folder.mkdir(parents=True, exist_ok=True)
    out.to_parquet(folder / "liquidity.parquet", index=False)
    write_json(
        manifest,
        dict(
            holdout_accessed=False,
            source_sha256=digest(source / "manifest.json"),
            source_file_sha256=digest(source / "market.parquet"),
            source_code_sha256=digest(Path(__file__)),
            rows=len(out),
            files={"liquidity.parquet": digest(folder / "liquidity.parquet")},
        ),
    )
    print("Prepared lagged tail volume:", label, len(out), flush=True)


def persistence():
    path = P / "inputs/persistence.json"
    if path.exists():
        return
    base = ROOT / "data/processed/a_share_final_multifold_v32/inputs"
    meta = json.loads((base / "manifest.json").read_text())
    ctx = np.load(base / "context.npz")
    x = np.load(base / "rankx.npy", mmap_mode="r")
    cols = [
        meta["factor_columns"].index(n)
        for n in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    keys = (
        pq.read_table(base / "keys.parquet", columns=["security_id"])
        .column(0)
        .to_numpy()
    )
    pieces = []
    sources = {}
    for year in range(2016, 2020):
        folder = ROOT / f"data/processed/a_share_model_ensemble_v36/oof/year_{year}"
        m = json.loads((folder / "manifest.json").read_text())
        verify_cached_bundle(folder, m)
        if m["last_label_known"] >= f"{year}-01-01":
            raise ValueError("OOF model fitted with immature labels")
        a = np.load(folder / "predictions.npz")
        rows = a["rows"]
        dates = ctx["dates"][rows]
        if dates.max() >= np.datetime64("2020-01-01"):
            raise ValueError("Test period persistence fitting")
        risk = -np.column_stack([x[rows, c] for c in cols]).mean(axis=1)
        f = pd.DataFrame(
            {"security_id": keys[rows], "trade_date": pd.to_datetime(dates)}
        )
        for model, column in [("xgb", "xgb_final"), ("ridge", "ridge")]:
            f[model] = daily_rank(a[column], dates) + 0.65 * risk
        pieces.append(f)
        sources[str(folder.relative_to(ROOT))] = digest(folder / "manifest.json")
    f = pd.concat(pieces, ignore_index=True).sort_values(["security_id", "trade_date"])
    g = f.groupby("security_id", sort=False)
    lagdate = g.trade_date.shift(1)
    valid = (
        lagdate.notna()
        & (f.trade_date - lagdate).dt.days.le(7)
        & f.trade_date.lt(pd.Timestamp("2020-01-01"))
    )
    weights = 1 / f.loc[valid].groupby("trade_date").security_id.transform("size")
    result = {}
    for model in ["xgb", "ridge"]:
        before = g[model].shift(1)[valid].to_numpy()
        after = f.loc[valid, model].to_numpy()
        w = weights.to_numpy()
        rho = float(np.clip(np.sum(w * before * after) / np.sum(w * before**2), 0, 1))
        result[model] = dict(rho=rho, pairs=int(valid.sum()))
    write_json(
        path,
        dict(
            holdout_accessed=False,
            fit_start="2016-01-01",
            fit_end_exclusive="2020-01-01",
            latest_signal=str(f.trade_date.max().date()),
            definition="Date-equal zero-intercept AR(1) of past OOF risk-adjusted scores; proxy scenario, not estimated realized alpha decay",
            models=result,
            oof_sources=sources,
            input_manifest_sha256=digest(base / "manifest.json"),
            source_code_sha256=digest(Path(__file__)),
        ),
    )
    print("Training-only persistence:", result, flush=True)


def run():
    persistence()
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(liquidity, ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]))


if __name__ == "__main__":
    run()
