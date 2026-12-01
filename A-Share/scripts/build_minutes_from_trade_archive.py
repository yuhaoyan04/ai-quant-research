"""Aggregate checksummed ModelScope executions into regular-session one-minute OHLCV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from build_minute_qfq import save_partition_error
from quant_research.daily_execution_labels import QFQ
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


KEYS = ["instrument_id", "minute"]
COLUMNS = ["wind_code", "date", "time", "trade_code", "price", "volume"]


def summarize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    by = chunk.sort_values("sequence").groupby(KEYS, sort=False, observed=True)
    return by.agg(open=("price", "first"), high=("price", "max"), low=("price", "min"),
                  close=("price", "last"), shares=("shares", "sum"), amount=("amount", "sum"),
                  first=("sequence", "min"), last=("sequence", "max")).reset_index()


def aggregate(path: Path, day: str, daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    trades = pq.ParquetFile(path)
    prefix = daily["instrument_id"].str.slice(0, 2).str.upper()
    tickers = daily.set_index(daily["instrument_id"].str.slice(3) + "." + prefix)["instrument_id"].to_dict()
    all_rows = trades.metadata.num_rows
    available_codes = pa.array(tuple(tickers), type=trades.schema_arrow.field("wind_code").type)
    seen = 0
    collected = []
    for batch in trades.iter_batches(batch_size=800_000, columns=COLUMNS):
        codes = pc.ascii_upper(batch["wind_code"])
        include = pc.is_in(codes, value_set=available_codes)
        # Keep the timestamp and file position sort key exact when timestamps tie.
        rows = pc.indices_nonzero(include).to_numpy().astype(np.int64, copy=False)
        if not len(rows):
            seen += len(batch)
            continue
        stock = batch.take(rows).to_pandas()
        ticker = stock["wind_code"].str.upper()
        stock["instrument_id"] = ticker.map(tickers)
        trade_type = stock["trade_code"].str.lower()
        venue = stock["instrument_id"].str.slice(0, 2)
        executions = ((venue.eq("sh") & trade_type.isin(("0x00", "\0", "0")))
                      | (venue.eq("sz") & trade_type.isin(("f", "0"))))
        time = stock["time"].to_numpy(dtype="int64")
        early = (time >= 91_500_000) & (time <= 93_000_000)
        during = ((time > 93_000_000) & (time <= 113_000_000)) | ((time > 130_000_000) & (time <= 150_000_000))
        qty, raw = stock["volume"], stock["price"]
        valid = (executions & (early | during) & stock["date"].eq(int(day)) & qty.gt(0) & raw.gt(0)
                 & np.isfinite(qty) & np.isfinite(raw) & qty.eq(qty.round())).to_numpy()
        if valid.any():
            millis = time % 100_000
            minute = (time // 10_000_000) * 60 + (time // 100_000) % 100 + (millis > 0)
            piece = stock.loc[valid, ["instrument_id"]].copy()
            piece["minute"] = np.where(early[valid], 570, minute[valid])
            piece["price"] = raw.loc[valid].to_numpy() / 10_000
            piece["shares"] = qty.loc[valid].to_numpy().astype("int64")
            piece["amount"] = piece["price"] * piece["shares"]
            piece["sequence"] = time[valid] * (all_rows + 1) + seen + rows[valid]
            collected.append(summarize_chunk(piece))
        seen += len(batch)
    if not collected:
        raise ValueError(f"No matched stock executions on {day}")
    combined = pd.concat(collected, ignore_index=True)
    by = combined.groupby(KEYS, sort=True, observed=True)
    bars = by.agg(high=("high", "max"), low=("low", "min"), shares=("shares", "sum"), amount=("amount", "sum"))
    for name, positions in (("open", by["first"].idxmin()), ("close", by["last"].idxmax())):
        bars[name] = combined.loc[positions.to_numpy(), name].to_numpy()
    bars = bars.reset_index()
    check = bars.groupby("instrument_id", sort=False).agg(minute_shares=("shares", "sum"),
              minute_amount=("amount", "sum"), minute_close=("close", "last"), minutes_with_trades=("minute", "size"))
    audit = daily.set_index("instrument_id").join(check).reset_index()
    for out, actual, recorded in (("share_relative_error", "minute_shares", "volume"),
                                  ("amount_relative_error", "minute_amount", "amount")):
        audit[out] = (audit[actual] / audit[recorded] - 1).where(audit[recorded] > 0)
    audit["close_difference"] = audit["minute_close"] - audit["close"]
    bars["timestamp"] = pd.Timestamp(day) + pd.to_timedelta(bars.pop("minute"), unit="min")
    return bars[["instrument_id", "timestamp", "open", "high", "low", "close", "shares", "amount"]], audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--follow", action="store_true", help="process files as the downloader verifies them")
    args = parser.parse_args()
    inventory = json.loads((args.archive / "inventory.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    def build_available() -> None:
        for entry in inventory["files"]:
            file = args.archive / entry["path"]
            if not file.is_file() or file.stat().st_size != entry["bytes"]:
                continue
            day = file.parent.name
            destination = args.output / day
            error = destination / "error.json"
            if (destination / "manifest.json").is_file():
                continue
            if error.is_file() and json.loads(error.read_text())["input_digest"] == entry["sha256"]:
                continue
            date = pd.Timestamp(day).date()
            daily = pq.read_table(QFQ / f"daily/year={date.year}/data.parquet",
                                  columns=["instrument_id", "volume", "amount", "close"],
                                  filters=[("trade_date", "=", date), ("observed_trade", "=", True),
                                           ("canonical_security_day", "=", True)]).to_pandas()
            start = monotonic()
            try:
                if sha256_file(file) != entry["sha256"]:
                    raise ValueError("Trade file digest differs from the downloaded archive inventory")
                minute, audit = aggregate(file, day, daily)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                save_partition_error(error, entry["sha256"], f"{type(exc).__name__}: {exc}")
                continue
            destination.mkdir(exist_ok=True)
            for name, data in (("minutes", minute), ("daily_reconciliation", audit)):
                temp = destination / f".{name}.parquet"
                data.to_parquet(temp, index=False, compression="zstd")
                temp.replace(destination / f"{name}.parquet")
            summary = {"trade_date": str(date), "source_sha256": entry["sha256"], "minute_rows": len(minute),
                       "execution_order": "timestamp, original row position",
                       "eligible_instruments": len(daily), "matched_instruments": minute["instrument_id"].nunique(),
                       "eligible_by_exchange": daily.groupby(daily["instrument_id"].str[:2]).size().to_dict(),
                       "matched_by_exchange": minute.groupby(minute["instrument_id"].str[:2])["instrument_id"].nunique().to_dict(),
                       "seconds": monotonic() - start,
                       "files": {p.name: sha256_file(p) for p in destination.glob("*.parquet")}}
            temp = destination / ".manifest.json"
            temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            temp.replace(destination / "manifest.json")
            error.unlink(missing_ok=True)
            print(json.dumps(summary), flush=True)

    with exclusive_lock(args.output / ".build.lock"):
        build_available()
        progress = args.archive / "progress.json"
        while (args.follow and (args.archive / ".download.lock").exists()
               and json.loads(progress.read_text(encoding="utf-8"))["state"] == "running"):
            sleep(30)
            build_available()
        build_available()


if __name__ == "__main__":
    main()
