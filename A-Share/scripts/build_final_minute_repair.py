"""Verify remaining Shanghai sessions using the original one-minute evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import reconcile_bars, restore_odd_lots
from build_minute_qfq import BASE, read_bars, save_json, save_parquet
from quant_research.daily_pit import checked_hash
from quant_research.forward_data import exclusive_lock


ARCHIVE = BASE / "minute_open_archive_v1"
TDX = BASE / "minute_tdx_final_probe_v1"
OUTPUT = MINUTE_ROOT / "acceptance_candidates/final_minute_repair"


def repair(backlog: Path, output: Path) -> dict[str, int]:
    pending = pd.read_parquet(backlog)
    pending = pending.loc[pending["instrument_id"].str.startswith("sh.")]
    archive = json.loads((ARCHIVE / "inventory.json").read_text())
    files = {entry["path"]: entry["sha256"] for entry in archive["files"]}
    downloaded = {path.stem: path for path in TDX.glob("sh.*.parquet")}
    totals = {"archive": 0, "tdx": 0}
    for row in pending.itertuples(index=False):
        ticker = row.instrument_id
        day = row.trade_date
        evidence = {}
        if row.reason == "invalid_bar" and 2010 <= day.year <= 2011:
            branch = "archive"
            name = f"data/stock_1m/SH/{ticker[3:]}.parquet"
            if name not in files:
                continue
            raw = ARCHIVE / name
            digest = checked_hash(raw, files[name])
            frame = read_bars(raw, "archive_1m")
            frame = frame.loc[frame["timestamp"].dt.normalize().eq(day)].copy()
            if frame.empty or not frame["amount"].eq(frame["amount"].round()).all():
                continue
            shares = restore_odd_lots(frame, amount_rounding=1.0)
            fixed = frame.loc[shares.ne(frame["shares"])]
            if fixed.empty:
                continue
            evidence["recovered"] = [
                {"timestamp": item.timestamp.isoformat(), "amount": item.amount, "shares": int(shares.loc[item.Index])}
                for item in fixed.itertuples()
            ]
            evidence["amount_rounding_yuan"] = 1.0
            frame["shares"] = shares
        elif row.reason == "missing_bars":
            branch = "tdx"
            raw = downloaded.get(f"{ticker}-{day.date().isoformat()}")
            if raw is None:
                continue
            digest = checked_hash(raw, None)
            frame = pd.read_parquet(raw).sort_values("timestamp")
            clock = frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute
            minutes = [*range(571, 691), *range(781, 901)]
            if (clock.tolist() != minutes or not frame["timestamp"].dt.normalize().eq(day).all()
                    or not frame["instrument_id"].eq(ticker).all()):
                continue
            evidence["verified_session_minutes"] = len(minutes)
        else:
            continue

        daily = MINUTE_ROOT / f"daily/year={day.year}/data.parquet"
        reference = pd.read_parquet(daily, filters=[("instrument_id", "=", ticker), ("trade_date", "=", day)],
                                    columns=[*DAY_KEYS, *META, "close", "volume", "amount"])
        frame["trade_date"] = frame["timestamp"].dt.normalize().astype(reference["trade_date"].dtype)
        bars, quotes, _ = reconcile_bars(frame, reference, 1, sparse=False,
                                         allow_daily_difference=True, require_daily_close=False)
        if quotes.empty:
            continue
        if branch == "tdx" and not np.isclose(frame.iloc[-1]["close"], reference["close"].item(), atol=0.011, rtol=0):
            continue
        dest = output / branch / ticker / day.strftime("%Y%m%d")
        save_parquet(dest / "bars.parquet", bars)
        save_parquet(dest / "endpoints.parquet", quotes)
        save_json(dest / "manifest.json", {"input_digest": digest, "source": str(raw), "frequency_minutes": 1,
                  "matched_stock_days": len(quotes), **evidence})
        totals[branch] += len(quotes)
    save_json(output / "progress.json", totals)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backlog", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with exclusive_lock(args.output / ".build.lock"):
        print(repair(args.backlog, args.output), flush=True)
