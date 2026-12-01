"""Collect uncovered security-days and align native five-minute bars."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_minute_fallback_5m import reconcile_bars
from build_minute_qfq import BASE, DEFAULT, PRICE, align, save_json, save_parquet
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


RAW = BASE / "minute_bj_5m_v1"
ALIGNED = DEFAULT / "minute/source=bj_5m"
REPAIR_RAW = BASE / "minute_bj_5m_repair_v1"
REPAIR_ALIGNED = DEFAULT / "acceptance_candidates/bj_history"
START = pd.Timestamp("2026-08-07")
END = pd.Timestamp("2026-11-25")
REPAIR_START = pd.Timestamp("2025-09-10")
SERVER = "103.251.85.94"
PAGE_SIZE = 760


async def collect(client, ticker: str, first: pd.Timestamp, wait: float, max_bars: int = 9_120,
                  page_size: int = PAGE_SIZE) -> pd.DataFrame:
    from pytdxdata.models import KlinePeriod

    records = []
    first_bar_end = first.normalize() + pd.Timedelta(hours=9, minutes=35)
    for offset in range(0, max_bars, page_size):
        count = min(page_size, max_bars - offset)
        bars = await asyncio.wait_for(client.get_bars(ticker.replace(".", ""), KlinePeriod.MIN_5,
                                                      start=offset, count=count, concurrency=1, pipeline=1), 20)
        await asyncio.sleep(wait)
        records.extend((b.datetime, b.open, b.high, b.low, b.close, b.vol, b.amount) for b in bars)
        if len(bars) < count or min(b.datetime for b in bars) <= first_bar_end:
            break
    frame = pd.DataFrame(records, columns=["timestamp", *PRICE, "shares", "amount"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.assign(instrument_id=ticker).drop_duplicates().sort_values("timestamp")


async def build(server: str, wait: float, only: str | None, backlog: Path | None, raw_root: Path, output: Path,
                exchange: str = "bj", page_size: int = PAGE_SIZE) -> None:
    os.environ.setdefault("PYPYTDX_DATA_DISABLE_DECIMAL_SYNC", "1")
    from pytdxdata import TdxData
    from pytdxdata.config import get_ex_hosts, get_mac_hosts
    from pytdxdata.pool.pool import PoolTimeoutError
    from pytdxdata.protocol.commands.base import TdxDecodeError

    fields = ["instrument_id", "trade_date", "security_id", "qfq_segment_start_session", "anchor_date",
              "qfq_multiplier", "close", "volume", "amount"]
    first = REPAIR_START if backlog and exchange == "bj" else START
    years = range(first.year, END.year + 1)
    daily = pd.concat([pq.read_table(DEFAULT / f"daily/year={year}/data.parquet", columns=fields,
                                    filters=[("trade_date", ">=", first), ("trade_date", "<=", END)]).to_pandas(
                                        date_as_object=False) for year in years], ignore_index=True)
    daily = daily.loc[daily["instrument_id"].str.startswith(f"{exchange}.")]
    if backlog:
        keys = ["instrument_id", "trade_date"]
        target = pd.read_parquet(backlog, columns=keys)
        target["trade_date"] = target["trade_date"].astype(daily["trade_date"].dtype)
        daily = daily.merge(target, on=keys, validate="one_to_one")
    if only:
        daily = daily.loc[daily["instrument_id"].eq(only)]
    if daily.empty:
        raise ValueError(f"No matching {exchange} exchange days in the daily reference")
    finished = {}
    errors = {}
    expected = daily["instrument_id"].nunique()
    servers = list(dict.fromkeys([server, *get_mac_hosts()[:3]])) if exchange != "bj" else [server]

    def progress(state: str) -> None:
        save_json(raw_root / ("sample_progress.json" if only else "progress.json"),
                  {"state": state, "source": "TDX", "protocol_client": f"pytdxdata {version('pytdxdata')}",
                   "server": server, "server_candidates": servers, "page_size": page_size,
                   "start": first.date().isoformat(), "end": END.date().isoformat(),
                   "updated_utc": datetime.now(timezone.utc).isoformat(), "expected_files": expected,
                   "verified_files": len(finished), "expected_stock_days": len(daily),
                   "matched_stock_days": sum(row["matched_stock_days"] for row in finished.values()),
                   "amount_and_volume_compatible": sum(row["amount_and_volume_compatible"] for row in finished.values()),
                   "errors": errors})

    progress("running")
    failures = 0
    async with TdxData(standard_servers=servers, mac_servers=servers, ex_servers=get_ex_hosts()[:1],
                       pool_min=1, pool_max=1, mac_pool_cap=1, std_pool_cap=1, ex_pool_cap=1,
                       timeout=4, cache_dir=raw_root / ".tdx_cache") as client:
        for ticker, quotes in daily.groupby("instrument_id", sort=True):
            destination = output / ticker
            receipt = destination / "manifest.json"
            if receipt.is_file():
                finished[ticker] = json.loads(receipt.read_text())
                continue
            try:
                max_bars = 16_000 if first == REPAIR_START else 9_120
                bars = await collect(client, ticker, quotes["trade_date"].min(), wait, max_bars, page_size)
                bars = bars.loc[bars["timestamp"].ge(first) & bars["timestamp"].lt(END + pd.Timedelta(days=1))]
                if backlog:
                    dates = bars["timestamp"].dt.normalize().astype(quotes["trade_date"].dtype)
                    bars = bars.assign(trade_date=dates).loc[dates.isin(quotes["trade_date"])]
                if bars.empty:
                    raise ValueError("No requested trading dates returned")
                if backlog:
                    prices, audit, _ = reconcile_bars(bars, quotes, 5, sparse=False)
                else:
                    minute = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
                    if not ((minute.between(575, 690) | minute.between(785, 900)) & minute.mod(5).eq(0)).all():
                        raise ValueError("Unexpected bar timestamps in the native archive")
                    prices, audit = align(bars, quotes, 5)
                if audit.empty:
                    raise ValueError("Native bars cannot be reconciled with the daily amounts and volumes")
                compatible = (audit["share_relative_error"].abs().le(0.005)
                              & audit["amount_relative_error"].abs().le(0.005))
                if not compatible.any():
                    raise ValueError("Native bars cannot be reconciled with the daily amounts and volumes")
            except (OSError, TimeoutError, PoolTimeoutError, TdxDecodeError, ValueError) as exc:
                errors[ticker] = f"{type(exc).__name__}: {exc}"
                network_failure = isinstance(exc, (OSError, TimeoutError, PoolTimeoutError))
                failures = failures + 1 if network_failure or not backlog else 0
                progress("running")
                if failures >= 5:
                    break
                await asyncio.sleep(wait)
                continue
            raw = raw_root / "by_instrument" / f"{ticker}.parquet"
            save_parquet(raw, bars)
            save_parquet(destination / "bars.parquet", prices)
            save_parquet(destination / "endpoints.parquet", audit)
            report = {"input_digest": sha256_file(raw), "server_candidates": servers, "page_size": page_size,
                      "raw_rows": len(bars), "aligned_rows": len(prices),
                      "expected_stock_days": len(quotes), "matched_stock_days": len(audit),
                      "amount_and_volume_compatible": int(compatible.sum()),
                      "max_share_relative_error": float(np.nanmax(audit["share_relative_error"].abs())),
                      "max_amount_relative_error": float(np.nanmax(audit["amount_relative_error"].abs()))}
            save_json(receipt, report)
            finished[ticker] = report
            failures = 0
            progress("running")
            print(ticker, report, flush=True)
    progress("complete" if len(finished) == expected else "pass_finished" if backlog and failures < 5 else "incomplete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=SERVER)
    parser.add_argument("--request-interval", type=float, default=1.5)
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE)
    parser.add_argument("--only", help="collect and validate a single instrument")
    parser.add_argument("--missing", type=Path, help="try uncovered days in a separate staging directory")
    parser.add_argument("--exchange", choices=("bj", "sh", "sz"), default="bj")
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.request_interval <= 0:
        parser.error("Expected a positive request interval")
    if not 1 <= args.page_size <= 800:
        parser.error("Expected a page size between 1 and 800")
    if args.exchange != "bj" and args.missing is None:
        parser.error("Shanghai and Shenzhen collections require an acceptance backlog")
    raw, output = (REPAIR_RAW, REPAIR_ALIGNED) if args.missing else (RAW, ALIGNED)
    if args.exchange != "bj":
        raw = BASE / f"minute_{args.exchange}_5m_repair_v1"
        output = DEFAULT / f"acceptance_candidates/{args.exchange}_late"
    raw = args.raw_output or raw
    output = args.output or output
    raw.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".build.lock"):
        asyncio.run(build(args.server, args.request_interval, args.only, args.missing, raw, output,
                          args.exchange, args.page_size))


if __name__ == "__main__":
    main()
