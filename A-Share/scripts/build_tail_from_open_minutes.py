"""Reconcile downloaded one-minute bars and retain the two actual tail aggregates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_research.daily_execution_labels import QFQ
from quant_research.experiment_registry import sha256_file


CLOCK = np.r_[np.arange(570, 691), np.arange(781, 901)]
# End-stamped bars 14:51 through 15:00, partitioned at 14:55.
SLICES = (("145500000", slice(-10, -5)), ("150000000", slice(-5, None)))
COLS = ("instrument_id", "trade_date", "bar_end", "shares", "amount")
SCHEMA = pa.schema(zip(COLS, (pa.string(), pa.string(), pa.string(), pa.int64(), pa.float64())))


def aggregate(path: Path, code: str, daily: pd.DataFrame) -> tuple[pa.Table, Counter]:
    tape = pq.read_table(path, columns=["timestamp", "close", "volume", "turnover"])
    clock = tape["timestamp"].to_numpy()
    times = clock.astype("datetime64[m]")
    if not np.array_equal(clock, times) or np.any(np.diff(times) <= np.timedelta64(0, "m")):
        raise ValueError(f"Invalid or duplicate minute timestamps: {path}")
    days, starts, sizes = np.unique(times.astype("datetime64[D]"), return_index=True, return_counts=True)
    wanted = pd.Index(daily["trade_date"].to_numpy(dtype="datetime64[D]"))
    positions = pd.Index(days).get_indexer(wanted)
    matched = positions >= 0
    counts = Counter(missing_minute_day=int((~matched).sum()))
    rows = np.flatnonzero(matched)
    complete = sizes[positions[rows]] == len(CLOCK)
    counts["incomplete_day_grid"] += int((~complete).sum())
    rows = rows[complete]
    grid = starts[positions[rows], None] + np.arange(len(CLOCK))
    exact = np.all(times[grid].astype("int64") % 1440 == CLOCK, axis=1)
    counts["incomplete_day_grid"] += int((~exact).sum())
    rows, grid = rows[exact], grid[exact]
    volume = tape["volume"].to_numpy()[grid]
    amount = tape["turnover"].to_numpy()[grid]
    close = tape["close"].to_numpy()[grid[:, -1]]
    quality = np.all(np.isfinite(volume) & np.isfinite(amount) & (volume >= 0) & (amount >= 0), axis=1)
    day = daily.iloc[rows]
    match = (quality & (volume.sum(axis=1) == day["volume"].to_numpy())
             & (np.abs(amount.sum(axis=1) - day["amount"].to_numpy()) <= np.maximum(1, day["amount"].to_numpy() * 1e-6))
             & (np.abs(close - day["close"].to_numpy()) <= 0.005))
    counts["daily_reconciliation_failed"] += int((~match).sum())
    vol, money = volume[match, -10:], amount[match, -10:]
    active = (vol.sum(axis=1) > 0) & (money.sum(axis=1) > 0)
    for _, section in SLICES:
        active &= (vol[:, section].sum(axis=1) == 0) == (money[:, section].sum(axis=1) == 0)
    counts["no_usable_tail_trade"] += int((~active).sum())
    counts["accepted"] = int(active.sum())
    dates = wanted[rows[match][active]].strftime("%Y-%m-%d")
    result = []
    for end, section in SLICES:
        values = {"instrument_id": [code] * len(dates), "trade_date": dates, "bar_end": [end] * len(dates),
                  "shares": vol[active, section].sum(axis=1), "amount": money[active, section].sum(axis=1)}
        result.append(pa.Table.from_pydict(values, schema=SCHEMA))
    return pa.concat_tables(result), counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be a new path")
    inv = args.archive / "inventory.json"
    inventory = json.loads(inv.read_text(encoding="utf-8"))
    files = {}
    for entry in inventory["files"]:
        path = args.archive / entry["path"]
        if path.is_file() and path.stat().st_size == entry["bytes"]:
            files[f"{path.parent.name.lower()}.{path.stem}"] = path
    if not files:
        raise ValueError("No verified archive files to audit")
    universe = []
    for year in range(2010, 2027):
        universe.append(pq.read_table(QFQ / f"daily/year={year}/data.parquet",
                                      columns=["instrument_id", "trade_date", "close", "volume", "amount"],
                                      filters=[("instrument_id", "in", list(files)), ("observed_trade", "=", True),
                                               ("canonical_security_day", "=", True)]))
    frame = pa.concat_tables(universe).to_pandas()
    # The provider's last day ends at 10:21, so the complete-day denominator stops at 2026-08-06.
    frame = frame[frame["trade_date"].to_numpy(dtype="datetime64[D]") <= np.datetime64("2026-08-06")]
    tasks = [(files[code], code, daily) for code, daily in frame.groupby("instrument_id", sort=True)]
    counts = Counter()
    by_market: dict[str, Counter] = {ex: Counter() for ex in ("sh", "sz", "bj")}
    args.output.mkdir(parents=True)
    target = args.output / "tail_bars.parquet"
    with ThreadPoolExecutor(max_workers=args.workers) as pool, pq.ParquetWriter(target, SCHEMA, compression="zstd") as writer:
        for (_, code, _), (bars, audit) in zip(tasks, pool.map(lambda task: aggregate(*task), tasks), strict=True):
            if len(bars):
                writer.write_table(bars)
            counts.update(audit)
            by_market[code[:2]].update(audit)
    if sum(counts.values()) != len(frame):
        raise ValueError("Minute data audit does not reconcile to the daily universe")
    manifest = {"source": inventory["source"], "inventory_sha256": sha256_file(inv), "archive_files": len(files),
                "securities_matched": len(tasks), "expected_stock_days": len(frame), "counts": counts,
                "by_market": by_market, "sha256": sha256_file(target),
                "reconciliation": "full 241 minute marks, exact daily shares, daily amount within max(1 yuan, 1e-6 relative), close within 0.005 yuan"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
