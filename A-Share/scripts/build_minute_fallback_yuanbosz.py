"""Reconcile requested security-days from the public yuanbosz minute archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import reconcile_bars, restore_odd_lots
from build_minute_qfq import BASE, PRICE, save_json, save_parquet
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


RAW = BASE / "minute_yuanbosz_archive_v1"
OUTPUT = MINUTE_ROOT / "acceptance_candidates/yuanbosz"
OHLC_FIELDS = [*PRICE, "volume_source", "amount_source"]
SOURCE_FIELDS = ["trade_date", "symbol", "minute", *OHLC_FIELDS, "bar_type", "trade_time_timezone"]


def read_bars(raw: Path, quotes: pd.DataFrame, ticker: str, *, rounded: bool = False) -> tuple[pd.DataFrame, int]:
    days = quotes["trade_date"].dt.date.tolist()
    bars = pq.read_table(raw, columns=SOURCE_FIELDS, filters=[("trade_date", "in", days)]).to_pandas()
    if (not bars["symbol"].eq(ticker.upper()).all() or not bars["bar_type"].eq("ohlc").all()
            or not bars["trade_time_timezone"].eq("Asia/Shanghai").all()):
        raise ValueError("Unexpected security, bar type, or timezone")
    bars["trade_date"] = pd.to_datetime(bars["trade_date"]).astype(quotes["trade_date"].dtype)
    bars["timestamp"] = pd.to_datetime(bars["trade_date"].dt.strftime("%Y%m%d") + bars["minute"],
                                       format="%Y%m%d%H%M", errors="raise")
    bars["instrument_id"] = ticker
    for field in OHLC_FIELDS:
        bars[field] = pd.to_numeric(bars[field], errors="coerce")
    shares = bars.pop("volume_source").mul(100)
    bars["shares"] = shares.round().where(np.isclose(shares, shares.round(), rtol=0, atol=1e-7))
    bars["amount"] = bars.pop("amount_source")
    bars = bars.loc[~(bars[PRICE].eq(0).all(axis=1) & bars["shares"].eq(0) & bars["amount"].eq(0))].copy()
    recovered = 0
    if ticker.startswith("bj."):
        shares = restore_odd_lots(bars, rounded=rounded)
        recovered = int(shares.ne(bars["shares"]).where(shares.notna(), False).sum())
        bars["shares"] = shares
    return bars[[*DAY_KEYS, "timestamp", *PRICE, "shares", "amount"]], recovered


def build(raw_root: Path, output: Path, *, rounded: bool = False, target: Path | None = None,
          allow_daily_difference: bool = False) -> dict:
    inventory = json.loads((raw_root / "inventory.json").read_text())
    digest_by_path = json.loads((raw_root / "publisher_manifest.json").read_text())["files"]
    request = raw_root / "request.parquet"
    requested = pd.read_parquet(request)
    request_sha = sha256_file(request)
    if target is not None:
        keys = pd.read_parquet(target, columns=DAY_KEYS)
        keys["trade_date"] = keys["trade_date"].astype(requested["trade_date"].dtype)
        requested = requested.merge(keys, on=DAY_KEYS, validate="one_to_one")
        request_sha = f"{request_sha}:{sha256_file(target)}"
    if rounded:
        initial = json.loads((OUTPUT / "progress.json").read_text())
        if initial["state"] != "pass_finished" or initial["checked_files"] != len(inventory["files"]):
            raise ValueError("The initial archive alignment must finish before retrying rounded lots")
        verified = [pd.read_parquet(path, columns=DAY_KEYS) for path in OUTPUT.glob("year=*/*/endpoints.parquet")]
        if not verified:
            raise ValueError("The initial archive alignment must finish before retrying rounded lots")
        accepted = pd.concat(verified, ignore_index=True).assign(accepted=True)
        accepted["trade_date"] = accepted["trade_date"].astype(requested["trade_date"].dtype)
        requested = requested.loc[requested["instrument_id"].str.startswith("bj.")].merge(
            accepted, on=DAY_KEYS, how="left", validate="one_to_one")
        requested = requested.loc[requested["accepted"].isna()].drop(columns="accepted")
    status = output / "progress.json"
    groups = dict(tuple(requested.groupby("path", sort=False)))
    recovery = "rounded_lot_records_recovered" if rounded else "zero_lot_records_recovered"
    counts = {"expected_files": len(groups), "requested_stock_days": len(requested),
              "checked_files": 0, "files_with_accepted_days": 0, "matched_days": 0, "accepted_stock_days": 0,
              recovery: 0, "failed_files": 0}
    daily = {}
    for item in inventory["files"]:
        raw = raw_root / item["path"]
        if not raw.is_file():
            continue
        member = raw.relative_to(raw_root / "tables/minute_bars").as_posix()
        if member not in groups:
            continue
        quotes = groups[member]
        ticker = quotes["instrument_id"].iloc[0]
        year = int(quotes["trade_date"].dt.year.iloc[0])
        dest = output / f"year={year}" / ticker
        receipt = dest / "manifest.json"
        checkpoint = output / "attempts" / f"year={year}" / f"{ticker}.json"
        expected = digest_by_path[member]
        if checkpoint.exists():
            result = json.loads(checkpoint.read_text())
            if result["source_sha256"] != expected or result["request_sha256"] != request_sha:
                raise ValueError(f"Archive or request changed for {member}")
        else:
            result = {"path": item["path"], "source_sha256": expected, "request_sha256": request_sha,
                      "source_revision": inventory["source"]["revision"], "target_stock_days": len(quotes),
                      "matched_days": 0, "accepted_stock_days": 0, recovery: 0}
            try:
                if item.get("sha256") is not None and item["sha256"] != expected:
                    raise ValueError("Hub and publisher manifest disagree about the file digest")
                if sha256_file(raw) != expected:
                    raise ValueError("File digest differs from the publisher manifest")
                if year not in daily:
                    fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
                    day_ref = pd.read_parquet(MINUTE_ROOT / f"daily/year={year}/data.parquet", columns=fields)
                    day_ref["trade_date"] = day_ref["trade_date"].astype(requested["trade_date"].dtype)
                    daily[year] = day_ref.merge(requested[DAY_KEYS], on=DAY_KEYS, validate="one_to_one")
                reference = daily[year].loc[daily[year]["instrument_id"].eq(ticker)]
                bars, recovered = read_bars(raw, reference, ticker, rounded=rounded)
                aligned, endpoints, matched = reconcile_bars(bars, reference, 1, sparse=False,
                                                           allow_daily_difference=allow_daily_difference)
                result.update({"matched_days": matched, "accepted_stock_days": len(endpoints), recovery: recovered})
                if not aligned.empty:
                    save_parquet(dest / "bars.parquet", aligned)
                    save_parquet(dest / "endpoints.parquet", endpoints)
                    save_json(receipt, {**result, "input_digest": expected, "rows": len(aligned)})
            except (ValueError, OSError, KeyError, TypeError) as error:
                result["error"] = str(error)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            save_json(checkpoint, result)
        counts["checked_files"] += 1
        counts["failed_files"] += int("error" in result)
        counts["files_with_accepted_days"] += int(result["accepted_stock_days"] > 0)
        for field in ("matched_days", "accepted_stock_days", recovery):
            counts[field] += result[field]
        if counts["checked_files"] % 25 == 0:
            save_json(status, {"state": "aligning", **counts})
    save_json(status, {"state": "pass_finished", **counts})
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retry-rounded-lots", action="store_true")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--allow-daily-difference", action="store_true")
    args = parser.parse_args()
    if (args.target or args.allow_daily_difference) and args.output is None:
        parser.error("A modified request needs its own output directory")
    output = args.output or (OUTPUT.with_name("yuanbosz_rounded_lots") if args.retry_rounded_lots else OUTPUT)
    if args.retry_rounded_lots and output.resolve() == OUTPUT.resolve():
        parser.error("Retry output must be separate from the initial archive alignment")
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".build.lock"):
        print(build(args.raw, output, rounded=args.retry_rounded_lots, target=args.target,
                    allow_daily_difference=args.allow_daily_difference), flush=True)
