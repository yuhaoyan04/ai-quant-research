"""Build 14:50–15:00 VWAP from verified unadjusted five-minute bars."""

from __future__ import annotations

import argparse
import json
import math
import socket
import time
from collections import Counter
from pathlib import Path

import baostock as bs
import pandas as pd
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


DAILY = ROOT / "data/a_share_full/daily"
FIELDS = "date,time,code,close,volume,amount,adjustflag"
CLOCKS = set(pd.date_range("09:35", "11:30", freq="5min").strftime("%H%M%S000")) | set(
    pd.date_range("13:05", "15:00", freq="5min").strftime("%H%M%S000")
)
TAIL = {"145500000", "150000000"}
ACCESS_DENIED = "10001011"


def capture(task: tuple[str, str, str, dict]) -> tuple[list[dict], Counter]:
    code, start, end, daily = task
    rows = []
    counts: Counter = Counter()
    response = bs.query_history_k_data_plus(code, FIELDS, start_date=start, end_date=end,
                                            frequency="5", adjustflag="3")
    frame = response.get_data() if response.error_code == "0" else None
    if response.error_code != "0":
        counts[f"api_error_{response.error_code}"] += len(daily)
        return rows, counts
    if frame is None or frame.empty:
        counts["empty_or_incomplete_response"] += len(daily)
        return rows, counts
    frame["clock"] = frame["time"].str[8:]
    for name in ("volume", "amount", "close"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")

    groups = dict(tuple(frame.groupby("date", sort=False)))
    for day, (volume, amount, close) in daily.items():
        bars = groups.get(day)
        if bars is None or len(bars) != len(CLOCKS) or set(bars["clock"]) != CLOCKS:
            counts["incomplete_grid"] += 1
            continue
        numeric = bars[["volume", "amount", "close"]]
        if (numeric.isna().any().any() or numeric.lt(0).any().any()
                or not bars["code"].eq(code).all() or not bars["adjustflag"].eq("3").all()):
            counts["invalid_bar"] += 1
            continue
        final = bars.loc[bars["clock"].eq("150000000"), "close"].iloc[0]
        if (bars["volume"].sum() != volume or abs(bars["amount"].sum() - amount) > max(1, amount * 1e-8)
                or abs(final - close) > 0.005):
            counts["daily_reconciliation_failed"] += 1
            continue
        tail = bars.loc[bars["clock"].isin(TAIL)]
        if tail["volume"].sum() <= 0 or tail["amount"].sum() <= 0:
            counts["no_tail_trade"] += 1
            continue
        for bar in tail.itertuples(index=False):
            rows.append({"instrument_id": code, "trade_date": day, "bar_end": bar.clock,
                         "shares": int(bar.volume), "amount": float(bar.amount)})
        counts["accepted"] += 1
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--request-interval", type=float, default=1.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not math.isfinite(args.request_interval) or args.request_interval <= 0:
        parser.error("Request interval must be finite and positive")
    filters = [("trade_date", ">=", args.start), ("trade_date", "<=", args.end), ("trade_status", "=", 1)]
    source = []
    for year in range(int(args.start[:4]), int(args.end[:4]) + 1):
        path = DAILY / f"year={year}/data.parquet"
        source.append(pq.read_table(path, filters=filters, columns=["instrument_id", "trade_date", "volume", "amount", "close"]).to_pandas())
    daily = pd.concat(source, ignore_index=True).dropna()
    shsz = daily[daily["instrument_id"].str.startswith(("sh.", "sz."))]
    tasks = [
        (code, args.start, args.end, {day: (volume, amount, close) for day, volume, amount, close in
                                     rows[["trade_date", "volume", "amount", "close"]].itertuples(index=False, name=None)})
        for code, rows in shsz.groupby("instrument_id", sort=True)
    ]
    captured = []
    totals: Counter = Counter()
    with exclusive_lock(DAILY.parent / ".baostock_minute_capture.lock"):
        socket.setdefaulttimeout(20)
        result = bs.login()
        if result.error_code != "0":
            raise RuntimeError(f"BaoStock login {result.error_code}: {result.error_msg}")
        try:
            next_start = time.monotonic()
            for index, task in enumerate(tasks, 1):
                time.sleep(max(0.0, next_start - time.monotonic()))
                next_start = time.monotonic() + args.request_interval
                received, counts = capture(task)
                captured.extend(received)
                totals.update(counts)
                if counts[f"api_error_{ACCESS_DENIED}"]:
                    totals["not_requested_after_access_denied"] += sum(len(t[3]) for t in tasks[index:])
                    break
                if index % 500 == 0 or index == len(tasks):
                    print(f"{index}/{len(tasks)} securities; {totals['accepted']:,} accepted stock-days", flush=True)
        finally:
            if not totals[f"api_error_{ACCESS_DENIED}"]:
                bs.logout()
    if not captured:
        raise RuntimeError(f"No observations passed tail VWAP validation: {dict(totals)}")
    args.output.mkdir(parents=True)
    target = args.output / "tail_bars.parquet"
    frame = pd.DataFrame(captured).sort_values(["trade_date", "instrument_id", "bar_end"])
    frame.to_parquet(target, compression="zstd", index=False)
    manifest = {"source": "BaoStock query_history_k_data_plus, frequency=5, adjustflag=3", "start_date": args.start,
                "end_date": args.end, "eligible_shsz_days": len(shsz), "outside_shsz_days": len(daily) - len(shsz),
                "counts": totals, "bar_ends": sorted(TAIL), "request_interval_seconds": args.request_interval,
                "sha256": sha256_file(target)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
