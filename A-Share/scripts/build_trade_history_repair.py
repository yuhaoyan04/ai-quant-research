"""Recover requested historical security-days from published trade archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import sleep

import pandas as pd

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import reconcile_bars
from build_minute_qfq import BASE, save_json, save_parquet
from build_minutes_from_trade_archive import aggregate
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


RAW = BASE / "trades_history_gap_v1"
OUTPUT = MINUTE_ROOT / "acceptance_candidates/history_trades"
ALIASES = BASE / "minute_alt_zip_v1/exchange_aliases/sse_historical_codes.csv"


def daily_reference(request: pd.DataFrame) -> pd.DataFrame:
    fields = [*DAY_KEYS, *META, "volume", "amount", "close"]
    years = []
    for year, part in request.groupby(request["trade_date"].dt.year):
        daily = pd.read_parquet(MINUTE_ROOT / f"daily/year={year}/data.parquet", columns=fields,
                                filters=[("instrument_id", "in", part["instrument_id"].unique().tolist())])
        daily["trade_date"] = daily["trade_date"].astype(request["trade_date"].dtype)
        years.append(part.merge(daily, on=DAY_KEYS, validate="one_to_one"))
    return pd.concat(years, ignore_index=True)


def reconcile_date(file: Path, day: str, daily: pd.DataFrame, aliases: pd.DataFrame) -> tuple:
    dated = daily.merge(aliases, on="instrument_id", how="left", validate="one_to_one")
    codes = dated["historical_code"].where(dated["trade_date"].le(dated["last_trade_date"]),
                                           dated["instrument_id"])
    if codes.duplicated().any():
        raise ValueError("Historical codes do not uniquely identify the requested securities")
    published = pd.Series(dated["instrument_id"].to_numpy(), index=codes).to_dict()
    trades, _ = aggregate(file, day, dated.assign(instrument_id=codes))
    trades["instrument_id"] = trades["instrument_id"].map(published)
    trades["trade_date"] = trades["timestamp"].dt.normalize().astype(daily["trade_date"].dtype)
    return reconcile_bars(trades, daily, 1, sparse=True)


def build(raw: Path, output: Path, *, follow: bool) -> dict:
    inventory = json.loads((raw / "inventory.json").read_text())
    request = raw / "request.parquet"
    quotes = daily_reference(pd.read_parquet(request, columns=DAY_KEYS))
    request_sha = sha256_file(request)
    aliases = pd.read_csv(ALIASES, parse_dates=["last_trade_date"])
    groups = dict(tuple(quotes.groupby(quotes["trade_date"].dt.strftime("%Y%m%d"))))
    attempts = output / "attempts"
    attempts.mkdir(exist_ok=True)
    records = {}
    while True:
        for item in inventory["files"]:
            file = raw / item["path"]
            day = file.parent.name
            if day in records or not file.is_file() or file.stat().st_size != item["bytes"]:
                continue
            checkpoint = attempts / f"{day}.json"
            identity = {"input_digest": item["sha256"], "request_sha256": request_sha,
                        "source_revision": inventory["source"]["revision"]}
            if checkpoint.is_file():
                result = json.loads(checkpoint.read_text())
                if any(result[key] != expected for key, expected in identity.items()):
                    raise ValueError(f"Prior attempt uses a different source or request for {day}")
            else:
                result = {}
            old_no_match = (result.get("error") == f"No matched stock executions on {day}"
                            and not result.get("literal_null_trade_code"))
            if not result or old_no_match:
                result = {**identity, "literal_null_trade_code": True,
                          "accepted_stock_days": 0, "matched_stock_days": 0}
                try:
                    if sha256_file(file) != item["sha256"]:
                        raise ValueError("Trade file digest differs from the inventory")
                    aligned, endpoints, matched = reconcile_date(file, day, groups[day], aliases)
                    result.update(matched_stock_days=matched, accepted_stock_days=len(endpoints))
                    if not aligned.empty:
                        dest = output / day
                        save_parquet(dest / "bars.parquet", aligned)
                        save_parquet(dest / "endpoints.parquet", endpoints)
                        save_json(dest / "manifest.json", {**result, "rows": len(aligned)})
                except (ValueError, OSError, KeyError, TypeError) as error:
                    result["error"] = str(error)
                save_json(checkpoint, result)
                print(day, result, flush=True)
            records[day] = result
        progress = raw / "progress.json"
        active = (follow and (raw / ".download.lock").is_file() and progress.is_file()
                  and json.loads(progress.read_text())["state"] == "running")
        counts = {"state": "running" if active else "pass_finished", "requested_stock_days": len(quotes),
                  "expected_files": len(inventory["files"]), "checked_files": len(records),
                  "source_unavailable_dates": inventory.get("unavailable_dates", []),
                  "accepted_stock_days": sum(r["accepted_stock_days"] for r in records.values()),
                  "matched_stock_days": sum(r["matched_stock_days"] for r in records.values()),
                  "failed_files": sum("error" in r for r in records.values())}
        save_json(output / "progress.json", counts)
        if not active:
            return counts
        sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output / ".build.lock"):
        print(build(args.raw, args.output, follow=args.follow), flush=True)
