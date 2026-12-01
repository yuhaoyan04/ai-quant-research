"""Signal-day inputs for concentration and gross exposure controls."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file


def sectors_at_signal(root: Path, manifest: dict, first: date, last: date) -> dict:
    parts = []
    columns = ["security_id", "trade_date", "industry_broad_code", "industry_snapshot_date", "industry_update_date"]
    for year in range(first.year, last.year + 1):
        name = f"daily/year={year}/data.parquet"
        path = root / name
        if sha256_file(path) != manifest["partitions"][name]["sha256"]:
            raise ValueError(f"Changed industry source {path}")
        rows = pq.ParquetFile(path).read(columns=columns).to_pandas(date_as_object=False)
        known = (rows.trade_date.between(pd.Timestamp(first), pd.Timestamp(last))
                 & rows.industry_snapshot_date.le(rows.trade_date) & rows.industry_update_date.le(rows.trade_date)
                 & rows.industry_broad_code.notna())
        parts.append(rows.loc[known, columns[:3]])
    frame = pd.concat(parts, ignore_index=True)
    return {day.date(): dict(zip(g.security_id, g.industry_broad_code, strict=True))
            for day, g in frame.groupby("trade_date", sort=False)}


def market_exposure(path: Path, last: date) -> dict:
    prices = pd.read_parquet(path, columns=["instrument_id", "trade_date", "close"],
                             filters=[("trade_date", ">=", "2018-01-01"), ("trade_date", "<=", str(last)),
                                      ("instrument_id", "in", ["sh.000852", "sh.000905"])])
    close = prices.pivot(index="trade_date", columns="instrument_id", values="close").sort_index()
    if close[["sh.000852", "sh.000905"]].isna().any().any() or (close <= 0).any().any():
        raise ValueError("Incomplete historical exposure prices")
    close.index = pd.to_datetime(close.index).date
    return exposures_from_prices(close)


def exposures_from_prices(close: pd.DataFrame) -> dict:
    """Compute long-only gross exposure from completed historical sessions."""
    small, mid = close["sh.000852"], close["sh.000905"]
    drawdown = small / small.rolling(60).max() - 1

    def hysteresis(window: int) -> pd.Series:
        gap = mid / mid.rolling(window).mean() - 1
        signal = pd.Series(np.select([gap.gt(.015), gap.lt(-.015)], [1., 0.], default=np.nan), index=gap.index)
        return signal.ffill().fillna(0)

    agreement = sum((price.gt(price.rolling(n).mean()).astype(float)
                     for price in (small, mid) for n in (90, 180)))
    cash = .5 * hysteresis(90) + .5 * hysteresis(180)
    volatility = mid.pct_change(fill_method=None).rolling(60).std() * np.sqrt(252)
    vol_scale = (.15 / volatility).clip(0, 1).fillna(0)
    return {
        "trend_drawdown": (.4 + .3 * small.gt(small.rolling(120).mean()) + .3 * drawdown.ge(-.10)).to_dict(),
        "dual_trend": (.5 + .25 * mid.gt(mid.rolling(90).mean()) + .25 * mid.gt(mid.rolling(180).mean())).to_dict(),
        "dual_hysteresis": (.5 + .25 * hysteresis(90) + .25 * hysteresis(180)).to_dict(),
        "market_agreement": (.45 + .55 * agreement / 4).to_dict(),
        "dual_cash": cash.to_dict(),
        "dual_floor20": (.2 + .8 * cash).to_dict(),
        "fast_cash": (.5 * hysteresis(40) + .5 * hysteresis(120)).to_dict(),
        "multi_cash": (sum(mid.gt(mid.rolling(n).mean()).astype(float) for n in (20, 60, 120, 240)) / 4).to_dict(),
        "momentum_cash": (.5 * mid.pct_change(126, fill_method=None).gt(0)
                          + .5 * small.pct_change(63, fill_method=None).gt(0)).to_dict(),
        "dual_vol": (cash * vol_scale).to_dict(),
        "drawdown_cash": (mid.gt(mid.rolling(120).mean())
                          & (mid / mid.rolling(60).max() - 1).gt(-.12)).astype(float).to_dict(),
        "consensus_cash": (agreement / 4).to_dict(),
    }


def stock_gate_sets(frame: pd.DataFrame) -> dict:
    """Entry/retention screens on already completed signal-day raw factors."""
    observed=frame.max_drawdown_60d.dropna()
    if not observed.between(0,1).all():
        raise ValueError("Maximum drawdown factor must be a nonnegative loss fraction")
    masks={
        "above20":frame.ma_gap_20d.gt(0),
        "above60":frame.ma_gap_60d.gt(0),
        "dd10":frame.max_drawdown_60d.le(.10),
        "dd20":frame.max_drawdown_60d.le(.20),
        "price5":frame.close.ge(5),
        "price3":frame.close.ge(3),
    }
    return {key:{d:frozenset(g.security_id) for d,g in frame.loc[mask].groupby("trade_date",sort=False)} for key,mask in masks.items()}


def read_stock_gates(root: Path, manifest: dict, first: date, last: date) -> dict:
    frames=[]
    for year in range(first.year,last.year+1):
        name=f"daily/year={year}/data.parquet"
        path=root/name
        if sha256_file(path)!=manifest["partitions"][name]["sha256"]:
            raise ValueError("Changed stock gate history")
        rows=pq.read_table(path,columns=["trade_date","security_id","ma_gap_20d","ma_gap_60d","max_drawdown_60d","close"]).to_pandas()
        rows.trade_date=pd.to_datetime(rows.trade_date).dt.date
        frames.append(rows.loc[rows.trade_date.between(first,last)])
    return stock_gate_sets(pd.concat(frames,ignore_index=True))


def external_exposures(root: Path, last: date) -> tuple[dict, dict]:
    """Read immutable, time-bounded portfolio exposures from a trained controller."""
    import json
    receipt=json.loads((root/"manifest.json").read_text())
    if receipt["holdout_accessed"] or receipt["research_end_exclusive"]!="2025-01-01":
        raise ValueError("External exposure crossed the sealed research boundary")
    if pd.Timestamp(receipt["last_label_known"])>=pd.Timestamp(receipt["training_cutoff_exclusive"]):
        raise ValueError("External exposure training labels were not mature")
    path=root/receipt["exposure"]["path"]
    if sha256_file(path)!=receipt["exposure"]["sha256"]:
        raise ValueError("Changed external exposure file")
    frame=pd.read_parquet(path)
    frame.trade_date=pd.to_datetime(frame.trade_date)
    modes=[c for c in frame if c!="trade_date"]
    allowed={"external_ridge","external_boost","external_consensus","external_guarded","external_constant","external_ridge_smooth","external_oof","external_oof_smooth","external_huber_oof"}
    if not set(modes)<=allowed or not modes or frame.trade_date.duplicated().any() or frame.trade_date.max()>=pd.Timestamp("2025-01-01"):
        raise ValueError("Invalid external exposure dates or modes")
    if not np.isfinite(frame[modes]).all().all() or not ((frame[modes]>=0)&(frame[modes]<=1)).all().all():
        raise ValueError("External exposure must remain finite and long only")
    if "training_segments" in receipt:
        covered = np.zeros(len(frame), dtype=int)
        for segment in receipt["training_segments"]:
            start = pd.Timestamp(segment["signal_start"])
            end = pd.Timestamp(segment["signal_end_exclusive"])
            cutoff = pd.Timestamp(segment["training_cutoff_exclusive"])
            if not pd.Timestamp(segment["last_label_known"]) < cutoff <= start < end:
                raise ValueError("Stitched exposure used an immature or future training label")
            covered += (frame.trade_date.ge(start) & frame.trade_date.lt(end)).to_numpy()
        if not (covered == 1).all():
            raise ValueError("Stitched exposure segments must cover every signal once")
    frame=frame.loc[frame.trade_date.le(pd.Timestamp(last))]
    frame.trade_date=frame.trade_date.dt.date
    values={mode:dict(zip(frame.trade_date,frame[mode],strict=True)) for mode in modes}
    provenance={"manifest_sha256":sha256_file(root/"manifest.json"),"exposure_sha256":receipt["exposure"]["sha256"],"last_label_known":receipt["last_label_known"],"training_cutoff_exclusive":receipt["training_cutoff_exclusive"]}
    return values,provenance
