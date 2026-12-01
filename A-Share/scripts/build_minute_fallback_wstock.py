"""Check native five-minute CSV exports obtained with the official WStock trial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import reconcile_bars
from build_minute_qfq import BASE, PRICE, save_json, save_parquet
from quant_research.daily_pit import checked_hash
from quant_research.forward_data import exclusive_lock


RAW = BASE / "minute_wstock_early_v1"
OUTPUT = MINUTE_ROOT / "acceptance_candidates/wstock_trial"
CSV_COLUMNS = {"Date": "timestamp", "Open": "open", "Low": "low", "High": "high", "Close": "close",
               "Volume": "shares", "Amount": "amount"}


def read_bars(path: Path, ticker: str, dates: pd.Series, first: str, last: str) -> pd.DataFrame:
    bars = pd.read_csv(path, usecols=list(CSV_COLUMNS)).rename(columns=CSV_COLUMNS)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], format="%Y-%m-%d %H:%M:%S")
    bars["trade_date"] = bars["timestamp"].dt.normalize().astype(dates.dtype)
    if not bars["trade_date"].between(pd.Timestamp(first), pd.Timestamp(last)).all():
        raise ValueError("The CSV contains dates outside its source WDZ file")
    bars = bars.loc[bars["trade_date"].isin(dates)].copy()
    bars["shares"] = bars["shares"].mul(100)
    bars["instrument_id"] = ticker
    placeholders = bars[PRICE].eq(0).all(axis=1) & bars["shares"].eq(0) & bars["amount"].eq(0)
    return bars.loc[~placeholders, [*DAY_KEYS, "timestamp", *PRICE, "shares", "amount"]]


def build(raw_root: Path, output: Path, backlog: Path | None = None) -> dict:
    raw_manifest = json.loads((raw_root / "progress.json").read_text())
    exports = json.loads((raw_root / "trial_exports.json").read_text())
    request = pd.read_parquet(raw_root / "trial_request.parquet", columns=DAY_KEYS)
    request_sha = checked_hash(raw_root / "trial_request.parquet", exports["request_sha256"])
    backlog_sha = None
    if backlog is not None:
        backlog_sha = checked_hash(backlog, None)
        remaining = pd.read_parquet(backlog, columns=DAY_KEYS)
        remaining["trade_date"] = remaining["trade_date"].astype(request["trade_date"].dtype)
        request = request.merge(remaining, on=DAY_KEYS, validate="one_to_one")
    counts = {"files_checked": 0, "matched_stock_days": 0, "accepted_stock_days": 0, "failed_files": 0}
    daily = {}
    for period, section in exports["periods"].items():
        archive = raw_root / f"wstock_SHSZ_{period}_5Min.wdz"
        archive_sha = checked_hash(archive, raw_manifest["files"][period]["sha256"])
        year = int(period[:4])
        if year not in daily:
            fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
            reference = pd.read_parquet(MINUTE_ROOT / f"daily/year={year}/data.parquet", columns=fields)
            reference["trade_date"] = reference["trade_date"].astype(request["trade_date"].dtype)
            daily[year] = reference.merge(request, on=DAY_KEYS, validate="one_to_one")
        for item in section["files"]:
            ticker = item["instrument_id"]
            if not ticker.endswith(item["trial_suffix"]):
                raise ValueError(f"Exported code is outside its trial entitlement: {ticker}")
            quotes = daily[year].loc[daily[year]["instrument_id"].eq(ticker)]
            if backlog is not None:
                quotes = quotes.loc[quotes["trade_date"].between(pd.Timestamp(section["first"]), pd.Timestamp(section["last"]))]
                if quotes.empty:
                    continue
            dest = output / f"year={year}" / ticker / period
            receipt = dest / "manifest.json"
            result_path = output / "attempts" / period / f"{ticker}.json"
            expected = {"archive_sha256": archive_sha, "input_digest": item["sha256"],
                        "request_sha256": request_sha, "volume_unit": "lots of 100 shares",
                        "source_period": period, "trial_suffix": item["trial_suffix"], "csv_path": item["path"]}
            if backlog_sha is not None:
                expected["backlog_sha256"] = backlog_sha
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if any(result[key] != value for key, value in expected.items()):
                    raise ValueError(f"Exported CSV or request changed for {ticker} {period}")
            else:
                result = {**expected, "matched_stock_days": 0, "accepted_stock_days": 0}
                try:
                    raw = raw_root / item["path"]
                    checked_hash(raw, item["sha256"])
                    bars = read_bars(raw, ticker, quotes["trade_date"], section["first"], section["last"])
                    aligned, endpoints, matched = reconcile_bars(
                        bars, quotes, 5, sparse=False, allow_daily_difference=backlog is not None,
                        require_daily_close=backlog is None)
                    result.update(matched_stock_days=matched, accepted_stock_days=len(endpoints))
                    if len(endpoints):
                        save_parquet(dest / "bars.parquet", aligned)
                        save_parquet(dest / "endpoints.parquet", endpoints)
                        save_json(receipt, {**result, "rows": len(aligned)})
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    result["error"] = str(exc)
                result_path.parent.mkdir(parents=True, exist_ok=True)
                save_json(result_path, result)
            counts["files_checked"] += 1
            counts["failed_files"] += int("error" in result)
            for field in ("matched_stock_days", "accepted_stock_days"):
                counts[field] += result[field]
    save_json(output / "progress.json", {"state": "pass_finished", **counts, "requested_stock_days": len(request)})
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--backlog", type=Path, help="recheck only unresolved security-days under the current acceptance rule")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output / ".build.lock"):
        print(build(args.raw, args.output, args.backlog), flush=True)
