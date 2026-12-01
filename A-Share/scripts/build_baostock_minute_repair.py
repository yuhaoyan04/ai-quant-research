"""Recover requested security-days from BaoStock's unadjusted five-minute feed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import sleep

import baostock as bs
import pandas as pd

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import reconcile_bars
from build_minute_qfq import BASE, PRICE, save_json, save_parquet
from capture_tail_baostock import CLOCKS
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


RAW = BASE / "minute_baostock_gap_v1"
OUTPUT = MINUTE_ROOT / "acceptance_candidates/baostock_gap"
FIELDS = ",".join(["date", "time", "code", *PRICE, "volume", "amount", "adjustflag"])


def build(request: Path, raw: Path, output: Path) -> dict:
    expected = pd.read_parquet(request, columns=DAY_KEYS).drop_duplicates()
    digest = sha256_file(request)
    result = {"source": "BaoStock", "frequency": "5", "adjustflag": "3",
              "request_sha256": digest, "requested_stock_days": len(expected),
              "matched_stock_days": 0, "accepted_stock_days": 0, "errors": {}}
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock login failed with code {login.error_code}")
    try:
        for ticker, target in expected.groupby("instrument_id", sort=True):
            first = target["trade_date"].min().date().isoformat()
            last = target["trade_date"].max().date().isoformat()
            raw_file = raw / f"{ticker}.parquet"
            receipt = raw_file.with_suffix(".json")
            source = {"instrument_id": ticker, "first": first, "last": last, "fields": FIELDS, "request_sha256": digest}
            if receipt.is_file():
                witness = json.loads(receipt.read_text())
                if any(witness[key] != val for key, val in source.items()) or sha256_file(raw_file) != witness["sha256"]:
                    raise ValueError(f"Captured rows changed for {ticker}")
                captured = pd.read_parquet(raw_file)
            else:
                response = bs.query_history_k_data_plus(ticker, FIELDS, start_date=first, end_date=last,
                                                        frequency="5", adjustflag="3")
                if response.error_code != "0":
                    result["errors"][ticker] = response.error_code
                    sleep(1.5)
                    continue
                captured = response.get_data()
                save_parquet(raw_file, captured)
                save_json(receipt, {**source, "sha256": sha256_file(raw_file), "rows": len(captured)})
                sleep(1.5)
            if captured.empty:
                continue
            bars = captured.rename(columns={"code": "instrument_id", "volume": "shares"}).copy()
            if not bars["instrument_id"].eq(ticker).all() or not bars["adjustflag"].eq("3").all():
                raise ValueError(f"Unexpected security or adjustment flag for {ticker}")
            bars["trade_date"] = pd.to_datetime(bars["date"]).astype(target["trade_date"].dtype)
            bars["timestamp"] = pd.to_datetime(bars["time"], format="%Y%m%d%H%M%S%f")
            clock = bars["time"].str.slice(8)
            complete = clock.groupby(bars["trade_date"]).apply(lambda s: len(s) == len(CLOCKS) and set(s) == CLOCKS)
            bars = bars.loc[bars["trade_date"].isin(complete[complete].index)].copy()
            for field in [*PRICE, "shares", "amount"]:
                bars[field] = pd.to_numeric(bars[field], errors="coerce")
            for year, days in target.groupby(target["trade_date"].dt.year):
                daily = pd.read_parquet(MINUTE_ROOT / f"daily/year={year}/data.parquet",
                                        columns=[*DAY_KEYS, *META, "close", "volume", "amount"],
                                        filters=[("instrument_id", "=", ticker)])
                daily["trade_date"] = daily["trade_date"].astype(days["trade_date"].dtype)
                quotes = days.merge(daily, on=DAY_KEYS, validate="one_to_one")
                aligned, endpoints, matched = reconcile_bars(
                    bars.loc[bars["trade_date"].isin(quotes["trade_date"])], quotes, 5, sparse=False)
                result["matched_stock_days"] += matched
                result["accepted_stock_days"] += len(endpoints)
                if not aligned.empty:
                    dest = output / f"year={year}" / ticker
                    save_parquet(dest / "bars.parquet", aligned)
                    save_parquet(dest / "endpoints.parquet", endpoints)
                    save_json(dest / "manifest.json", {**source, "input_digest": sha256_file(raw_file),
                                                        "rows": len(aligned), "accepted_stock_days": len(endpoints)})
    finally:
        bs.logout()
    save_json(output / "progress.json", {"state": "pass_finished", **result})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output / ".build.lock"):
        print(build(args.missing, args.raw, args.output), flush=True)
