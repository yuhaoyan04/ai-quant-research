"""Backfill missing stock-days from an independently reconciled five-minute archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_intraday_5m_qfq import DAY_KEYS, DEFAULT as FIVE, META, MINUTE_ROOT
from build_minute_qfq import BASE, PRICE, align, save_json, save_parquet, save_partition_error
from quant_research.daily_pit import checked_hash
from quant_research.forward_data import exclusive_lock


ARCHIVE = BASE / "minute_alt_5m_2026_v1"
ARCHIVE_HISTORY = BASE / "minute_alt_5m_history_v1"
OUTPUT = MINUTE_ROOT / "minute/source=fallback_5m"
ARCHIVE_END = pd.Timestamp("2026-11-19")
HISTORICAL_END = pd.Timestamp("2026-08-06")
INPUT_COLUMNS = ["stock_code", "date", "datetime", *PRICE, "volume", "amount"]


def indexed(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([frame["instrument_id"], frame["trade_date"].to_numpy(dtype="datetime64[D]")])


def confirmed_history_gaps(daily: pd.DataFrame) -> pd.DataFrame:
    primary = json.loads((BASE / "minute_open_archive_v1/inventory.json").read_text())["files"]
    paths = [Path(entry["path"]) for entry in primary]
    in_archive = {f"{path.parent.name.lower()}.{path.stem}" for path in paths}
    daily = daily.loc[daily["trade_date"].le(HISTORICAL_END), DAY_KEYS]
    start, stop = daily["trade_date"].min(), daily["trade_date"].max()
    wanted = set(daily["instrument_id"])
    available_parts = []
    settled = set()
    for path in (FIVE / "audit/source=archive_1m").glob("*/*/manifest.json"):
        instrument = f"{path.parents[1].name.lower()}.{path.parent.name}"
        if instrument not in wanted:
            continue
        settled.add(instrument)
        available_parts.append(pd.read_parquet(path.parent / "endpoints.parquet", columns=DAY_KEYS,
                                              filters=[("trade_date", ">=", start), ("trade_date", "<=", stop)]))
    expected = daily.loc[~daily["instrument_id"].isin(in_archive) | daily["instrument_id"].isin(settled)]
    if not available_parts:
        return expected
    return expected.loc[~indexed(expected).isin(indexed(pd.concat(available_parts, ignore_index=True)))]


def backfill(raw: Path, quotes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    queries = quotes[DAY_KEYS].assign(stock_code=quotes["instrument_id"].str[3:])
    if queries.duplicated(["stock_code", "trade_date"]).any():
        raise ValueError("The fallback stock codes do not uniquely identify the requested sessions")
    start, end = quotes["trade_date"].min().date(), quotes["trade_date"].max().date()
    bars = pd.read_parquet(raw, columns=INPUT_COLUMNS, filters=[
        ("stock_code", "in", queries["stock_code"].unique().tolist()), ("date", ">=", start), ("date", "<=", end)
    ]).rename(columns={"datetime": "timestamp", "volume": "shares"})
    bars["trade_date"] = pd.to_datetime(bars.pop("date")).astype(quotes["trade_date"].dtype)
    bars = bars.merge(queries, on=["stock_code", "trade_date"], how="inner", validate="many_to_one")
    return reconcile_bars(bars, quotes, 5, sparse=True)


def restore_odd_lots(bars: pd.DataFrame, *, rounded: bool = False, amount_rounding: float = 0.005) -> pd.Series:
    price = bars[PRICE]
    amount = bars["amount"]
    shares = bars["shares"].copy()
    rounded_lots = shares.mod(100).eq(0) & shares.ge(0) if rounded else shares.eq(0)
    missing = (rounded_lots & amount.gt(0) & np.isfinite(amount)
               & np.isclose(price, price.round(2), rtol=2e-7, atol=1e-8).all(axis=1)
               & price.gt(0).all(axis=1))
    eligible = bars.loc[missing]
    rounding = eligible["amount"] * np.finfo(np.float32).eps + amount_rounding
    fewest = np.ceil((eligible["amount"] - rounding) / eligible["high"].round(2))
    most = np.floor((eligible["amount"] + rounding) / eligible["low"].round(2))
    unique = fewest.loc[fewest.eq(most) & fewest.ge(1) & fewest.sub(eligible["shares"]).abs().lt(100)]
    shares.loc[unique.index] = unique.astype(shares.dtype)
    return shares


def reconcile_bars(bars: pd.DataFrame, quotes: pd.DataFrame, minutes: int, *, sparse: bool,
                   allow_daily_difference: bool = False, require_daily_close: bool = True
                   ) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    if bars.empty:
        return bars, quotes.iloc[:0], 0
    clock = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
    in_session = ((clock.between(575, 690) | clock.between(785, 900)) & clock.mod(5).eq(0) if minutes == 5
                  else clock.between(570, 690) | clock.between(780, 900))
    prices = bars[PRICE]
    valid = (in_session & bars["timestamp"].dt.floor("min").eq(bars["timestamp"])
             & bars["timestamp"].dt.normalize().eq(bars["trade_date"])
             & np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
             & bars["high"].ge(prices[["open", "close", "low"]].max(axis=1))
             & bars["low"].le(prices[["open", "close", "high"]].min(axis=1))
             & np.isfinite(bars[["shares", "amount"]]).all(axis=1) & bars["shares"].ge(0) & bars["amount"].ge(0)
             & bars["shares"].eq(0).eq(bars["amount"].eq(0))
             & bars["shares"].eq(bars["shares"].round())
             & ~bars.duplicated(["instrument_id", "timestamp"], keep=False))
    invalid = indexed(bars.loc[~valid, DAY_KEYS].drop_duplicates())
    bars = bars.loc[~indexed(bars).isin(invalid)].sort_values("timestamp")
    if bars.empty:
        return bars, quotes.iloc[:0], 0
    adjusted, audit = align(bars, quotes, minutes, sparse=sparse)
    available = indexed(audit)
    accepted = np.ones(len(audit), dtype=bool)
    if require_daily_close:
        closing = (bars.groupby(DAY_KEYS)["close"].last() - quotes.set_index(DAY_KEYS)["close"]).abs()
        accepted &= available.isin(indexed(closing[closing.le(0.011)].reset_index()))
    if not allow_daily_difference:
        accepted &= audit["share_relative_error"].abs().le(0.005) & audit["amount_relative_error"].abs().le(0.005)
    good = indexed(audit.loc[accepted])
    return adjusted.loc[indexed(adjusted).isin(good)], audit.loc[accepted], len(audit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--missing", type=Path)
    group.add_argument("--confirmed-history", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--through", type=pd.Timestamp, help="only try requested security-days through this date")
    args = parser.parse_args()
    fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
    plan = pd.read_parquet(args.missing, columns=DAY_KEYS) if args.missing else None
    if plan is not None and args.through is not None:
        plan = plan.loc[plan["trade_date"].le(args.through) & plan["instrument_id"].str.startswith(("sh.", "sz."))]
    roots = (ARCHIVE,) if args.confirmed_history else (ARCHIVE_HISTORY, ARCHIVE)
    with exclusive_lock(args.output / ".build.lock"):
        existing = [pd.read_parquet(path.parent / "endpoints.parquet", columns=DAY_KEYS)
                    for path in args.output.glob("*/manifest.json")]
        present = indexed(pd.concat(existing, ignore_index=True)) if existing else None
        totals = {"requested": 0, "candidate_stock_days": 0, "accepted": 0, "failed_partitions": 0}
        for root in roots:
            inventory_path = root / "inventory.json"
            if not inventory_path.is_file():
                continue
            inventory = json.loads(inventory_path.read_text())
            for item in inventory["files"]:
                raw = root / item["path"]
                if not raw.is_file():
                    continue
                year = int(raw.parent.name.removeprefix("year="))
                end = ARCHIVE_END if year == 2026 else pd.Timestamp(f"{year}-12-31")
                daily = pq.read_table(MINUTE_ROOT / f"daily/year={year}/data.parquet", columns=fields,
                                      filters=[("trade_date", "<=", end)]).to_pandas(date_as_object=False)
                targets = (confirmed_history_gaps(daily) if plan is None else
                           plan.loc[plan["trade_date"].dt.year.eq(year), DAY_KEYS].copy())
                targets["trade_date"] = targets["trade_date"].astype(daily["trade_date"].dtype)
                if present is not None:
                    targets = targets.loc[~indexed(targets).isin(present)]
                targets = daily.merge(targets, on=DAY_KEYS, validate="one_to_one").sort_values(DAY_KEYS)
                if targets.empty:
                    continue
                try:
                    checked_hash(raw, item["sha256"])
                    build_file(raw, item, inventory["source"], targets, totals, args.output)
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    save_partition_error(args.output / f"error_{year}.json", item["sha256"], str(exc))
                    totals["failed_partitions"] += 1
        save_json(args.output / ("history_progress.json" if args.confirmed_history else "progress.json"), totals)
        print(totals, flush=True)


def build_file(raw: Path, item: dict, source: dict, targets: pd.DataFrame, totals: dict, output: Path) -> None:
    instruments = targets["instrument_id"].unique()
    totals["requested"] += len(targets)
    for start in range(0, len(instruments), 64):
        quotes = targets.loc[targets["instrument_id"].isin(instruments[start:start+64])]
        digest = hashlib.sha256((item["sha256"] + quotes[DAY_KEYS].to_csv(index=False)).encode()).hexdigest()
        dest = output / digest[:20]
        try:
            bars, audit, available = backfill(raw, quotes)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            save_partition_error(dest / "error.json", digest, f"{type(exc).__name__}: {exc}")
            totals["failed_partitions"] += 1
            continue
        totals["candidate_stock_days"] += available
        totals["accepted"] += len(audit)
        if audit.empty:
            continue
        save_parquet(dest / "bars.parquet", bars)
        save_parquet(dest / "endpoints.parquet", audit)
        save_json(dest / "manifest.json", {"input_digest": digest, "raw_sha256": item["sha256"],
                  "source": source, "requested_stock_days": len(quotes),
                  "candidate_stock_days": available, "matched_stock_days": len(audit)})
        save_json(output / "building.json", totals)


if __name__ == "__main__":
    main()
