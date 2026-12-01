"""Capture whole-market BaoStock daily files and reference data in one session."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from quant_research.free_ingest import weekly_dates
from quant_research.ingest import ROOT, Lake, merge_records
from quant_research.providers.baostock import BaoStockProvider
from quant_research.quality import validate_daily_bars


EXTRA_HISTORY = {"sh.689009": "2020-10-29", "sz.302132": "2025-02-17"}
BENCHMARKS = ("sh.000300", "sh.000905", "sh.000852")


def capture_per_security(lake: Lake, end: str) -> None:
    with BaoStockProvider(socket_timeout_seconds=30, max_attempts=2) as provider:
        for code, start in EXTRA_HISTORY.items():
            frame = provider.daily_bars(code, start, min(end, "2026-09-30"))
            if frame.empty:
                raise ValueError(f"No historical daily records for {code}")
            lake.write("supplemental_daily_bars", validate_daily_bars(frame).frame, key=code,
                       source="baostock.query_history_k_data_plus", request={"start": start, "end": end})
            print(f"{code}: {len(frame):,} supplemental historical rows", flush=True)
        for code in BENCHMARKS:
            frame = provider.daily_bars(code, "2026-10-01", end)
            lake.write("benchmark_daily_bars", validate_daily_bars(frame).frame, key=code,
                       source="baostock.query_history_k_data_plus", request={"end": end})


def capture(start: str, end: str, lake: Lake) -> None:
    lookahead = (date.fromisoformat(end) + timedelta(days=10)).isoformat()
    with BaoStockProvider(socket_timeout_seconds=40, max_attempts=2) as provider:
        calendar = provider.trade_calendar(start, lookahead)
        if calendar.empty or calendar["cal_date"].duplicated().any():
            raise ValueError("Empty or non-unique BaoStock calendar")
        combined_calendar = merge_records(lake.read("calendar", "SSE"), calendar, ["cal_date"])
        lake.write("calendar", combined_calendar.sort_values("cal_date"), key="SSE", source="baostock.query_trade_dates",
                   request={"start": start, "end": lookahead})
        days = calendar.loc[calendar["is_open"].astype(str).eq("1"), "cal_date"].sort_values()
        days = days.loc[days.le(end)]
        for day in days:
            if lake.table_path("daily_bars_market_validated", day).exists():
                continue
            frame = provider.market_daily_bars(day)
            if len(frame) < 4000 or not frame["trade_date"].eq(day).all():
                raise ValueError(f"Incomplete or mismatched market file for {day}: {len(frame)} rows")
            if frame["instrument_id"].duplicated().any() or not frame["adjustflag"].eq("3").all():
                raise ValueError(f"Unexpected key or adjustment flag for {day}")
            source = "baostock.query_daily_history_k_AStock"
            lake.write("daily_bars_market_raw", frame, key=day, source=source, request={"date": day})
            validated = validate_daily_bars(frame).frame
            lake.write("daily_bars_market_validated", validated, key=day,
                       source=f"{source}.validated", request={"date": day})
            print(f"{day} {len(frame):,} daily rows", flush=True)

        # Schedule against the lookahead calendar so a midweek end is not a weekly close.
        snapshot_days = sorted(set([*weekly_dates(calendar), end]).intersection(days))
        for day in snapshot_days:
            if lake.table_path("security_snapshot", day).exists():
                continue
            frame = provider.securities_asof(day)
            expected = lake.read("daily_bars_market_validated", day)
            coverage = expected["instrument_id"].isin(frame["instrument_id"]).mean()
            if coverage < 0.95 or frame["instrument_id"].duplicated().any():
                raise ValueError(f"Incomplete or duplicate security snapshot for {day}: {coverage:.2%}")
            lake.write("security_snapshot", frame.assign(asof_date=day, universe_definition="baostock_asof"),
                       key=day, source="baostock.query_all_stock", request={"day": day})
        month_ends = days.groupby(pd.to_datetime(days).dt.to_period("M")).max()
        for day in month_ends.to_list()[:-1]:
            if lake.table_path("industry_snapshot_baostock", day).exists():
                continue
            frame = provider.industry_asof(day)
            listed = lake.read("daily_bars_market_validated", day)
            coverage = listed["instrument_id"].isin(frame["instrument_id"]).mean()
            if coverage < 0.95 or frame["instrument_id"].duplicated().any():
                raise ValueError(f"Incomplete or duplicate industry snapshot for {day}: {coverage:.2%}")
            lake.write("industry_snapshot_baostock", frame.assign(asof_date=day), key=day,
                       source="baostock.query_stock_industry", request={"date": day})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--source-lake", type=Path, default=ROOT / "data" / "a_share_full" / "source_lake")
    parser.add_argument("--per-security", action="store_true", help="refresh ticker history additions and benchmark indices")
    args = parser.parse_args()
    if args.start > args.end or args.start < date(2025, 1, 1):
        parser.error("Start must be on or after 2025-01-01 and on or before end")
    lake = Lake(args.source_lake)
    if args.per_security:
        capture_per_security(lake, args.end.isoformat())
    else:
        capture(args.start.isoformat(), args.end.isoformat(), lake)


if __name__ == "__main__":
    main()
