"""Align downloaded intraday bars to the audited daily corporate-action chain."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quant_research.daily_execution_labels import QFQ
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


BASE = ROOT / "data/a_share_full"
DEFAULT = ROOT / "data/processed/minute_qfq_v1"
PRICE = ["open", "high", "low", "close"]
DAILY = ["instrument_id", "security_id", "trade_date", "available_date", "session_id", "close", "pre_close",
         "volume", "amount", "qfq_log_scale", "qfq_segment_start_session", "qfq_return_1d"]
EARLY_COLUMNS = {"日期": "date", "时间": "clock", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
                 "成交量": "shares", "成交额": "amount"}
ENDPOINTS = ["instrument_id", "trade_date", "qfq_segment_start_session", "preclose1455", "tail_vwap"]


def save_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def save_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temp, index=False, compression="zstd")
    temp.replace(path)


def save_partition_error(path: Path, digest: str, error: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, {"input_digest": digest, "error": error})
    print(f"{path.parent}: {error}", flush=True)


def load_daily(output: Path, qfq: Path) -> tuple[pd.DataFrame, dict]:
    manifest_path = qfq / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    pieces = []
    for relative, info in sorted(manifest["partitions"].items()):
        path = qfq / relative
        checked_hash(path, info["sha256"])
        table = pq.ParquetFile(path).read(columns=[*DAILY, "canonical_security_day", "observed_trade"])
        active = pc.and_(table["canonical_security_day"], table["observed_trade"])
        pieces.append(table.filter(active).select(DAILY).to_pandas(date_as_object=False))
    daily = pd.concat(pieces, ignore_index=True)
    verified = daily["qfq_return_1d"].notna()
    expected = daily.loc[verified, "close"] / daily.loc[verified, "pre_close"] - 1
    np.testing.assert_allclose(daily.loc[verified, "qfq_return_1d"], expected, rtol=0, atol=1e-12)
    groups = ["security_id", "qfq_segment_start_session"]
    anchors = daily.loc[daily.groupby(groups, sort=False)["session_id"].idxmax(),
                        [*groups, "trade_date", "qfq_log_scale"]]
    anchors = anchors.rename(columns={"trade_date": "anchor_date", "qfq_log_scale": "anchor_log_scale"})
    daily = daily.merge(anchors, on=groups, how="left", validate="many_to_one")
    daily["qfq_multiplier"] = np.exp(daily["qfq_log_scale"] - daily["anchor_log_scale"])
    if daily.duplicated(["instrument_id", "trade_date"]).any() or not daily["qfq_multiplier"].gt(0).all():
        raise ValueError("Invalid point-in-time daily keys or multipliers")
    for year, part in daily.groupby(daily["trade_date"].dt.year, sort=True):
        destination = output / f"daily/year={year}/data.parquet"
        if not destination.exists():
            save_parquet(destination, part)
    return daily, {"upstream_manifest_sha256": sha256_file(manifest_path), "observed_daily_rows": len(daily),
                   "verified_daily_returns": int(verified.sum()), "raw_daily_rows": manifest["rows"],
                   "daily_partitions": len(pieces)}


def align(bars: pd.DataFrame, daily: pd.DataFrame, minutes: int, *, sparse: bool = False
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = bars.assign(trade_date=pd.to_datetime(bars["timestamp"]).dt.normalize()).sort_values(
        ["instrument_id", "timestamp"])
    keys = ["instrument_id", "trade_date"]
    if bars.duplicated(["instrument_id", "timestamp"]).any():
        raise ValueError("Duplicate intraday bar")
    daily = daily.rename(columns={"close": "daily_close", "volume": "daily_volume", "amount": "daily_amount"})
    if "trade_date" in daily:
        bars["trade_date"] = bars["trade_date"].astype(daily["trade_date"].dtype)
    bars = bars.merge(daily, on=keys, how="inner", validate="many_to_one")
    for field in PRICE:
        bars[f"qfq_{field}"] = bars[field] * bars["qfq_multiplier"]
    prior = bars.groupby(keys, sort=False)["close"].shift()
    lag = bars.groupby(keys, sort=False)["timestamp"].diff()
    bars["minute_return"] = (bars["close"] / prior - 1).where(
        lag.eq(pd.Timedelta(minutes=minutes)) & bars["close"].gt(0) & prior.gt(0))
    clock = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
    group = bars.groupby(keys, sort=False)
    endpoints = group.agg(qfq_segment_start_session=("qfq_segment_start_session", "first"),
                          daily_volume=("daily_volume", "first"), daily_amount=("daily_amount", "first"),
                          minute_volume=("shares", "sum"), minute_amount=("amount", "sum"),
                          multiplier=("qfq_multiplier", "first")).reset_index()
    endpoints["share_relative_error"] = endpoints["minute_volume"] / endpoints["daily_volume"] - 1
    endpoints["amount_relative_error"] = endpoints["minute_amount"] / endpoints["daily_amount"] - 1
    preclose = bars.loc[clock.eq(895) & bars["qfq_close"].gt(0), [*keys, "qfq_close"]]
    endpoints = endpoints.merge(preclose.rename(columns={"qfq_close": "preclose1455"}), on=keys, how="left")
    window = bars.loc[clock.gt(890) & clock.le(900)].copy()
    window["usable"] = (np.isfinite(window[["shares", "amount"]]).all(axis=1)
                        & window["shares"].ge(0) & window["amount"].ge(0)
                        & window["shares"].eq(0).eq(window["amount"].eq(0)))
    tail = window.groupby(keys).agg(marks=("timestamp", "size"), usable=("usable", "all"),
                                    shares=("shares", "sum"), amount=("amount", "sum")).reset_index()
    endpoints = endpoints.merge(tail, on=keys, how="left", validate="one_to_one")
    # Early/modern clocked bars must include the whole window. For sparse ticks,
    # use all executions only where the full-day tape reconciles at the agreed tolerance.
    coverage = (endpoints["share_relative_error"].abs().le(0.005) & endpoints["amount_relative_error"].abs().le(0.005)
                if sparse else endpoints["marks"].eq(10 // minutes))
    valid = coverage & endpoints["usable"].eq(True) & endpoints["shares"].gt(0) & endpoints["amount"].gt(0)
    endpoints["tail_vwap"] = (endpoints["amount"] / endpoints["shares"] * endpoints["multiplier"]).where(valid)
    bars = bars[[*keys, "security_id", "timestamp", "qfq_segment_start_session", "anchor_date", "qfq_multiplier",
                 *PRICE, *(f"qfq_{p}" for p in PRICE), "shares", "amount", "minute_return"]]
    return bars, endpoints[[*ENDPOINTS, "share_relative_error", "amount_relative_error"]]


def ready_sources(base: Path, source: str):
    root = base / {"early_5m": "minute_early_5m_v1", "archive_1m": "minute_open_archive_v1",
                   "trades_1m": "minute_latest_2026_v1"}[source]
    if source == "trades_1m":
        for receipt in sorted(root.glob("*/manifest.json"), reverse=True):
            info = json.loads(receipt.read_text())
            yield receipt.parent / "minutes.parquet", receipt.parent.name, info["files"]["minutes.parquet"]
    else:
        if not (root / "inventory.json").exists():
            return
        for info in json.loads((root / "inventory.json").read_text())["files"]:
            file = root / info["path"]
            if file.is_file() and file.stat().st_size == info["bytes"]:
                key = f"{file.parents[1].name}/{file.stem}" if source == "early_5m" else f"{file.parent.name}/{file.stem}"
                yield file, key, info["sha256"] or info["git_oid"]


def read_bars(path: Path, source: str) -> pd.DataFrame:
    if source == "early_5m":
        bars = pd.read_csv(path, usecols=EARLY_COLUMNS.keys(), encoding="utf-8-sig").rename(columns=EARLY_COLUMNS)
        bars["timestamp"] = pd.to_datetime(bars.pop("date") + " " + bars.pop("clock"))
        bars["shares"] *= 100
        bars["instrument_id"] = f"{path.stem[:2]}.{path.stem[2:]}"
    elif source == "archive_1m":
        bars = pd.read_parquet(path, columns=["timestamp", *PRICE, "volume", "turnover"])
        bars = bars.rename(columns={"volume": "shares", "turnover": "amount"})
        bars = bars.loc[bars["timestamp"].lt(pd.Timestamp("2026-08-07"))].copy()
        bars["instrument_id"] = f"{path.parent.name.lower()}.{path.stem}"
    else:
        bars = pd.read_parquet(path)
    return bars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--qfq", type=Path, default=QFQ)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--limit-per-source", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output / ".build.lock"):
        contract = args.output / "daily_manifest.json"
        if contract.exists() and json.loads(contract.read_text())["upstream_manifest_sha256"] != sha256_file(
                args.qfq / "manifest.json"):
            raise ValueError("Output is tied to a different daily snapshot")
        daily, manifest = load_daily(args.output, args.qfq)
        save_json(contract, manifest)
        needed = ["instrument_id", "security_id", "trade_date", "qfq_segment_start_session", "anchor_date",
                  "qfq_multiplier", "close", "volume", "amount"]
        by_code = daily[needed].groupby("instrument_id", sort=False)
        sources = ("trades_1m", "early_5m", "archive_1m")
        progress = args.output / "progress.json"
        completed = {source: len(list(args.output.glob(f"minute/source={source}/**/manifest.json"))) for source in sources}
        while True:
            for source in sources:
                processed = 0
                for path, key, digest in ready_sources(args.base, source):
                    dest = args.output / f"minute/source={source}" / key
                    done = dest / "manifest.json"
                    error = dest / "error.json"
                    if done.exists():
                        if json.loads(done.read_text())["input_digest"] != digest:
                            if not error.exists() or json.loads(error.read_text())["input_digest"] != digest:
                                save_partition_error(error, digest, f"Source content changed: {path}")
                        continue
                    if error.exists() and json.loads(error.read_text())["input_digest"] == digest:
                        continue
                    try:
                        bars = read_bars(path, source)
                        codes = bars["instrument_id"].unique()
                        if len(codes) == 1:
                            quotes = by_code.get_group(codes[0]) if codes[0] in by_code.groups else daily[needed].iloc[:0]
                        else:
                            quotes = daily.loc[daily["trade_date"].eq(pd.Timestamp(key))
                                               & daily["instrument_id"].isin(codes), needed]
                        adjusted, endpoints = align(bars, quotes, 5 if source == "early_5m" else 1,
                                                    sparse=source == "trades_1m")
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        save_partition_error(error, digest, f"{type(exc).__name__}: {exc}")
                        continue
                    save_parquet(dest / "bars.parquet", adjusted)
                    save_parquet(dest / "endpoints.parquet", endpoints)
                    save_json(done, {"input_digest": digest, "raw_rows": len(bars), "aligned_rows": len(adjusted),
                                     "tail_vwap_rows": int(endpoints["tail_vwap"].notna().sum()),
                                     "preclose_rows": int(endpoints["preclose1455"].notna().sum())})
                    error.unlink(missing_ok=True)
                    processed += 1
                    completed[source] += 1
                    if processed % 25 == 0 or source == "trades_1m":
                        save_json(progress, {"aligned_partitions": completed, "state": "processing"})
                        print(source, processed, key, flush=True)
                    if args.limit_per_source and processed >= args.limit_per_source:
                        break
            working = any((args.base / name / lock).exists() for name, lock in (
                ("minute_early_5m_v1", ".download.lock"), ("minute_open_archive_v1", ".download.lock"),
                ("trades_latest_2026_v1", ".download.lock"), ("minute_latest_2026_v1", ".build.lock")))
            save_json(progress, {"aligned_partitions": completed,
                                 "state": "waiting_for_new_files" if args.follow and working else "pass_finished"})
            if not args.follow or not working:
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
