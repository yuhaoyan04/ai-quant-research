"""Extract and reconcile actual opening matches from local Level-2 Parquet tapes."""

import argparse
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


COLUMNS = ["wind_code", "date", "time", "trade_id", "trade_code", "price", "volume"]
OPEN_BATCH_START, CONTINUOUS_START = 92500000, 93000000
EXECUTION_CODES = ["F", "0X00", "0", "\0"]
CANCELLATION_CODES = ["C", "4"]


def matches(path, day, daily):
    """Map trade tape codes to canonical security-days, then reconcile raw open and volume."""
    source = pq.ParquetFile(path)
    instruments = daily.instrument_id.str.split(".").str[::-1].str.join(".").str.upper()
    symbols = pa.array(instruments.tolist(), type=pa.large_string())
    pieces = []
    for batch in source.iter_batches(batch_size=250_000, columns=COLUMNS, use_threads=True):
        window = pc.and_(pc.greater_equal(batch["time"], OPEN_BATCH_START), pc.less(batch["time"], CONTINUOUS_START))
        select = pc.and_(window, pc.is_in(pc.ascii_upper(batch["wind_code"]), symbols))
        selected = batch.filter(select)
        selection = selected.to_pandas()
        # Nullable UInt64 identifiers must not pass through a float64 round trip.
        selection["trade_id"] = selected["trade_id"].to_pandas(types_mapper=pd.ArrowDtype)
        if not selection.empty:
            pieces.append(selection)
    if not pieces:
        raise ValueError(f"No opening matches in tape for {day}")
    ticks = pd.concat(pieces, ignore_index=True)
    ticks["wind_code"] = ticks.wind_code.str.upper()
    counts = ticks.groupby("wind_code").size()
    types = ticks.trade_code.str.upper()
    # Unknown types can hide executions. Do not certify a partial volume sum.
    unknown = set(ticks.loc[~types.isin([*EXECUTION_CODES, *CANCELLATION_CODES]), "wind_code"])
    ticks = ticks.loc[types.isin(EXECUTION_CODES)].copy()
    key = ["wind_code", "time", "trade_id"]
    if not ticks.date.eq(int(day.replace("-", ""))).all():
        raise ValueError(f"Invalid tape date on {day}")
    duplicate = ticks.duplicated(key, keep=False)
    valid = np.isfinite(ticks[["price", "volume"]]).all(axis=1) & ticks.price.gt(0)
    valid &= ticks.volume.gt(0) & ticks.volume.mod(1).eq(0) & ~duplicate & ticks[key].notna().all(axis=1)
    noisy = set(ticks.loc[~valid, "wind_code"]) | unknown
    grouped = ticks.loc[valid].groupby("wind_code").agg(
        price_min=("price", "min"), price_max=("price", "max"), shares=("volume", "sum"))
    frame = daily.assign(wind_code=instruments).merge(grouped, how="left", on="wind_code", validate="one_to_one")
    frame["matches"] = frame.wind_code.map(counts).fillna(0).astype(int)
    frame["auction_price"] = frame.price_min / 10_000
    reconciled = (frame.price_min.eq(frame.price_max) & frame.open.gt(0)
                  & np.isclose(frame.auction_price, frame.open, atol=.005, rtol=0)
                  & frame.shares.le(frame.volume) & ~frame.wind_code.isin(noisy))
    rows = frame.loc[reconciled, ["security_id", "instrument_id", "auction_price", "shares", "matches"]].copy()
    rows["shares"] = rows.shares.astype("int64")
    rows = rows.rename(columns={"shares": "auction_volume_shares"}).assign(trade_date=day)
    stats = {"trade_date": day, "observed_positive_daily_open": len(frame), "securities_with_tape_records": int(frame.matches.gt(0).sum()),
             "verified_opening_matches": len(rows), "unreconciled_tape_securities": int((frame.matches.gt(0) & ~reconciled).sum()),
             "unknown_execution_code_securities": len(unknown), "invalid_execution_record_securities": len(noisy - unknown),
             "auction_share_of_day_median": float((frame.loc[reconciled, "shares"] / frame.loc[reconciled, "volume"]).median())}
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape-dir", type=Path, required=True)
    parser.add_argument("--daily", type=Path, required=True, help="Audited A-Share history.parquet")
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or len(args.dates) != len(set(args.dates)):
        parser.error("Use a new output directory and unique research dates")
    sources = json.loads((args.tape_dir / "inventory.json").read_text())
    inventory = {item["path"]: item for item in sources["files"]}
    pieces, summaries = [], []
    for value in sorted(args.dates):
        day = date.fromisoformat(value)
        if not date(2020, 1, 1) <= day < date(2025, 1, 1) or day.isoformat() != value:
            parser.error("Only 2020–2024 ISO dates are admitted")
        relpath = f"{day:%Y%m%d}/逐笔成交.parquet"
        tape = args.tape_dir / relpath
        with tape.open("rb") as file:
            sha = file_digest(file, "sha256").hexdigest()
        if sha != inventory[relpath]["sha256"]:
            raise ValueError(f"Tape bytes differ from the download inventory on {value}")
        daily = pd.read_parquet(
            args.daily, columns=["security_id", "instrument_id", "open", "volume"],
            filters=[("trade_date", "=", pd.Timestamp(day)), ("canonical_security_day", "=", True),
                     ("observed_trade", "=", True), ("open", ">", 0)],
        )
        daily = daily.loc[daily.instrument_id.str.startswith(("sh.", "sz."))].reset_index(drop=True)
        stocks, stats = matches(tape, value, daily)
        if not len(stocks):
            raise ValueError(f"No cross-checked auction matches on {value}")
        pieces.append(stocks)
        summaries.append({**stats, "tape_sha256": sha})
        print(stats, flush=True)
    args.output.mkdir(parents=True)
    output = args.output / "opening_auction.parquet"
    pd.concat(pieces, ignore_index=True).to_parquet(output, index=False)
    with output.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    with args.daily.open("rb") as file:
        daily_digest = file_digest(file, "sha256").hexdigest()
    (args.output / "manifest.json").write_text(json.dumps({
        "provider": sources["source"]["provider"], "repo": sources["source"]["repo"],
        "revision": sources["source"]["revision"], "sample_only": True,
        "holdout_accessed": False, "matches_sha256": digest, "daily_sha256": daily_digest, "days": summaries,
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
