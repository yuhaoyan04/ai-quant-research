"""Verify Beijing regular-session totals without modifying the daily research data."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from apply_daily_amount_repairs import DATE_AND_CODE, publish
from audit_intraday_5m import check_shard
from build_intraday_5m_qfq import DEFAULT as FIVE, save_json, save_parquet
from build_minute_qfq import BASE
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


RAW = BASE / "bse_session_reference_v1"
DAILY = FIVE.parent / "daily_pit_amount_verified_v1"
MINUTE = FIVE.parent / "minute_qfq_amount_verified_v1"
OUTPUT = FIVE.parent / "minute_qfq_session_verified_v1"
DISCLOSED_OUTPUT = FIVE.parent / "minute_qfq_session_disclosed_v1"
PRICE = ["open", "high", "low", "close"]
RULE = "https://www.bse.cn/uploads/6/file/public/202111/20211119182131_imqohh30d0.pdf"


def select_stock_days(blocks: pd.DataFrame | None = None) -> pd.DataFrame:
    columns = [*DATE_AND_CODE, *PRICE, "volume", "amount"]
    filters = [("instrument_id", ">=", "bj."), ("instrument_id", "<", "bk.")]
    daily = pd.concat([pd.read_parquet(path, columns=columns, filters=filters)
                       for path in sorted(DAILY.glob("daily/year=*/data.parquet"))], ignore_index=True)
    daily["trade_date"] = pd.to_datetime(daily["trade_date"]).dt.strftime("%Y-%m-%d")
    traded = daily["volume"].gt(0) & daily["trade_date"].ge("2021-11-15")
    average = daily["amount"].div(daily["volume"])
    outside = average.lt(daily["low"] - 0.005) | average.gt(daily["high"] + 0.005)
    daily = daily.loc[traded].assign(outside_price_range=outside.loc[traded])
    if blocks is not None:
        daily = daily.merge(blocks, on=DATE_AND_CODE, how="left", validate="one_to_one")
    else:
        daily = daily.assign(block_shares=np.nan, block_amount=np.nan)
    eligible = daily["outside_price_range"] | daily["block_shares"].notna()
    return daily.loc[eligible].sort_values(DATE_AND_CODE, ignore_index=True)


def parse_daily(raw: bytes, symbol: str) -> pd.DataFrame:
    table = pd.read_csv(io.BytesIO(raw), dtype={"symbol": str, "trade_date": str})
    required = {"symbol", "trade_date", *PRICE, "vol", "amount"}
    if (not required.issubset(table) or table.empty or not table["symbol"].eq(symbol).all()
            or not table["trade_date"].str.fullmatch(r"\d{8}").all() or table["trade_date"].duplicated().any()):
        raise ValueError(f"Unexpected daily data for {symbol}")
    return table


def daily_files(selected: pd.DataFrame) -> dict:
    instrument_ids = selected["instrument_id"].unique()
    known = json.loads((RAW / "inventory.json").read_text()) if (RAW / "inventory.json").is_file() else {}
    files, errors = known.get("files", {}), {}
    with requests.Session() as session:
        for index, instrument in enumerate(instrument_ids, start=1):
            symbol = f"{instrument[3:]}.BJ"
            url = f"https://money-tree.eyunzhu.com/daily_kline/origin/{symbol}.csv"
            target = RAW / f"{symbol}.csv"
            existing = files.get(instrument)
            try:
                if existing:
                    if sha256_file(target) != existing["sha256"]:
                        raise ValueError(f"Daily source changed: {target}")
                else:
                    time.sleep(4)
                    response = session.get(url, timeout=25)
                    if response.status_code in (429, 503):
                        delay = response.headers.get("Retry-After", "")
                        time.sleep(max(90, int(delay)) if delay.isdecimal() else 90)
                    response.raise_for_status()
                    table = parse_daily(response.content, symbol)
                    temporary = target.with_suffix(".tmp")
                    temporary.write_bytes(response.content)
                    temporary.replace(target)
                    files[instrument] = {"file": target.name, "url": url,
                                         "sha256": sha256_file(target), "rows": len(table)}
            except (OSError, requests.RequestException, ValueError) as error:
                errors[instrument] = str(error)
            save_json(RAW / "inventory.json", {"expected_instruments": len(instrument_ids),
                      "selected_stock_days": len(selected), "files": files, "errors": errors})
            if index % 20 == 0 or index == len(instrument_ids):
                print(f"{index}/{len(instrument_ids)} instruments checked, {len(errors)} errors", flush=True)
    return {instrument: files[instrument] for instrument in instrument_ids if instrument in files and instrument not in errors}


def verify_matches(selected: pd.DataFrame, files: dict) -> pd.DataFrame:
    verified = []
    for instrument, expected in selected.groupby("instrument_id", sort=False):
        origin = files.get(instrument)
        ticker = instrument[3:]
        receipt = FIVE / f"audit/source=archive_1m/BJ/{ticker}/manifest.json"
        if not receipt.is_file():
            continue
        days, error = check_shard(FIVE, receipt, sha256_file(receipt))
        if error:
            raise ValueError(error)
        days["trade_date"] = days["trade_date"].dt.strftime("%Y-%m-%d")
        rows = expected.merge(days[[*DATE_AND_CODE, "valid", "shares", "amount"]].rename(columns={"amount": "bar_amount"}),
                              on=DATE_AND_CODE, validate="one_to_one")
        rows["match_daily_source"] = False
        if origin is not None:
            path = RAW / origin["file"]
            if sha256_file(path) != origin["sha256"]:
                raise ValueError(f"Daily source changed: {path}")
            reference = parse_daily(path.read_bytes(), f"{ticker}.BJ")
            reference["trade_date"] = pd.to_datetime(reference["trade_date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
            reference["other_shares"] = reference["vol"] * 100
            reference["other_amount"] = reference["amount"] * 1000
            reference = reference.rename(columns={col: f"other_{col}" for col in PRICE})
            prices = [f"other_{col}" for col in PRICE]
            rows = rows.merge(reference[["trade_date", *prices, "other_shares", "other_amount"]], on="trade_date",
                              how="left", validate="one_to_one")
            same_prices = np.isclose(rows[PRICE], rows[prices], atol=0.00001, rtol=0).all(axis=1)
            exact_shares = np.isclose(rows["other_shares"], rows["shares"], atol=0.00001, rtol=0)
            close_amount = np.isclose(rows["other_amount"], rows["bar_amount"], atol=1, rtol=0)
            rows["match_daily_source"] = rows["outside_price_range"] & same_prices & exact_shares & close_amount
        rows["block_share_residual"] = rows["volume"] - rows["block_shares"] - rows["shares"]
        rows["block_amount_residual"] = rows["amount"] - rows["block_amount"] - rows["bar_amount"]
        # The gross daily feed can round to a lot and publish currency in ten-yuan increments.
        rows["match_block_disclosure"] = (rows["block_share_residual"].abs().le(50)
                                          & rows["block_amount_residual"].abs().le(5))
        lower_totals = rows["shares"].lt(rows["volume"]) & rows["bar_amount"].lt(rows["amount"])
        matched = rows["match_daily_source"] | rows["match_block_disclosure"]
        valid = rows["valid"] & matched & lower_totals & rows["shares"].gt(0)
        rows = rows.loc[valid].copy()
        if rows.empty:
            continue
        bars_path = FIVE / f"bars/source=archive_1m/BJ/{ticker}/data.parquet"
        if sha256_file(bars_path) != json.loads(receipt.read_text())["bars_sha256"]:
            raise ValueError(f"Minute shard changed: {bars_path}")
        bars = pd.read_parquet(bars_path, columns=["trade_date", "timestamp", *PRICE, "shares", "amount"])
        bars["trade_date"] = bars["trade_date"].dt.strftime("%Y-%m-%d")
        bars = bars.loc[bars["trade_date"].isin(rows["trade_date"])].sort_values("timestamp")
        within_price = bars["amount"].div(bars["shares"].where(bars["shares"].gt(0)))
        bars["in_price_range"] = (bars["shares"].eq(0) | (within_price.ge(bars["low"] - 0.005)
                                                        & within_price.le(bars["high"] + 0.005)))
        observed = bars.groupby("trade_date", sort=False).agg(bar_open=("open", "first"), bar_high=("high", "max"),
                      bar_low=("low", "min"), bar_close=("close", "last"), in_price_range=("in_price_range", "all"))
        rows = rows.merge(observed, on="trade_date", validate="one_to_one")
        same_range_and_close = np.isclose(rows[PRICE[1:]], rows[[f"bar_{col}" for col in PRICE[1:]]],
                                          atol=0.00001, rtol=0).all(axis=1)
        open_within_one_tick = rows["bar_open"].sub(rows["open"]).abs().le(0.01001)
        rows = rows.loc[same_range_and_close & open_within_one_tick & rows["in_price_range"]]
        rows = rows.rename(columns={"amount": "original_amount"})
        verified.append(rows.assign(corrected_volume=rows["shares"].astype("int64"),
                        corrected_amount=rows["bar_amount"].round(2), reference_url=(origin or {}).get("url"),
                        reference_sha256=(origin or {}).get("sha256"), receipt=str(receipt.relative_to(FIVE)),
                        receipt_sha256=sha256_file(receipt)))
    return pd.concat(verified, ignore_index=True) if verified else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--use-block-trades", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(RAW / ".build.lock"):
        if args.use_block_trades:
            inventory = json.loads((RAW / "block_trades/progress.json").read_text())
            source = RAW / "block_trades/beijing_block_trades.parquet"
            block_digest = sha256_file(source)
            if inventory["state"] != "complete" or inventory["beijing_sha256"] != block_digest:
                raise ValueError("The public block-trade archive is not yet verified")
            blocks = pd.read_parquet(source, columns=[*DATE_AND_CODE, "block_shares", "block_amount"])
            selected = select_stock_days(blocks)
            existing = json.loads((RAW / "inventory.json").read_text())
            files = {key: value for key, value in existing["files"].items() if key not in existing["errors"]}
            destination = DISCLOSED_OUTPUT
            root = RAW / "block_trades"
        else:
            selected = select_stock_days()
            save_parquet(RAW / "selected_stock_days.parquet", selected)
            files = daily_files(selected)
            destination = OUTPUT
            root = RAW
            block_digest = None
        if args.download_only:
            return
        verified = verify_matches(selected, files)
        print(f"{len(verified)}/{len(selected)} stock-days independently verified", flush=True)
        if verified.empty:
            return
        witness = root / "verified_regular_sessions.parquet"
        save_parquet(witness, verified)
        record = publish(MINUTE, destination, witness, verified, manifest_name="daily_manifest.json", regular_session=True)
        save_json(root / "manifest.json", {"rule": RULE, "selected_stock_days": len(selected), "source_instruments": len(files),
                  "block_archive_sha256": block_digest, "matched_block_disclosures": int(verified["match_block_disclosure"].sum()),
                  "verified_regular_sessions": record["verified_regular_sessions"]})


if __name__ == "__main__":
    main()
