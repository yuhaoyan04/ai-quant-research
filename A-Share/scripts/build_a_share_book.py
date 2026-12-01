"""Materialize daily ten-level snapshots from the public ModelScope Level-2 archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from sample_level2_archive import BASE_URL


ROOT = Path(__file__).resolve().parents[1]
PREFIXES = r"(?i)^(?:(?:60|68)\d{4}\.SH|(?:00|30)\d{4}\.SZ|(?:[48]\d{5}|92\d{4})\.BJ)$"
PRICES = [f"{side}_px{i}" for side in ("bid", "ask") for i in range(1, 11)]
VOLUMES = [f"{side}_vol{i}" for side in ("bid", "ask") for i in range(1, 11)]
QUOTE_PRICES = ["price", "open", "high", "low", "prev_close", "wavg_ask_px", "wavg_bid_px"]
FIELDS = ["wind_code", "date", "time", *QUOTE_PRICES, "cum_volume", "cum_amount", "num_trades",
          *PRICES, *VOLUMES, "tot_bid_vol", "tot_ask_vol"]
SNAPSHOTS = {"pre_close": (145500000, 145659999), "last": (145700000, 150500000)}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(url: str, path: Path, expected_bytes: int | None = None) -> dict:
    hasher = hashlib.sha256()
    size = 0
    with requests.get(url, timeout=(15, 90), stream=True) as response:
        response.raise_for_status()
        with path.open("wb") as out:
            for block in response.iter_content(2**20):
                out.write(block)
                hasher.update(block)
                size += len(block)
        if expected_bytes is not None and size != expected_bytes:
            raise ValueError(f"Expected {expected_bytes:,} bytes, received {size:,} for {url}")
        return {"source_url": url, "source_object": response.url.split("?", 1)[0], "source_bytes": size,
                "source_sha256": hasher.hexdigest(), "source_etag": response.headers.get("ETag")}


def snapshot_table(path: Path, day: str) -> pd.DataFrame:
    parquet = pq.ParquetFile(path)
    missing = set(FIELDS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Unknown quote schema on {day}: missing {sorted(missing)}")
    frames: dict[str, list[pd.DataFrame]] = {label: [] for label in SNAPSHOTS}
    for batch in parquet.iter_batches(batch_size=250_000, columns=FIELDS):
        codes = batch.column(batch.schema.get_field_index("wind_code"))
        times = batch.column(batch.schema.get_field_index("time"))
        dates = batch.column(batch.schema.get_field_index("date"))
        stocks = pc.and_(pc.match_substring_regex(codes, PREFIXES), pc.equal(dates, int(day)))
        for label, (first, last) in SNAPSHOTS.items():
            window = pc.and_(pc.greater_equal(times, first), pc.less_equal(times, last))
            selected = batch.filter(pc.and_(stocks, window)).to_pandas()
            if not selected.empty:
                selected["wind_code"] = selected["wind_code"].str.upper()
                frames[label].append(selected.sort_values("time", kind="stable").drop_duplicates("wind_code", keep="last"))
    available = []
    trading_day = date.fromisoformat(f"{day[:4]}-{day[4:6]}-{day[6:]}").isoformat()
    for label, pieces in frames.items():
        if not pieces:
            continue
        observations = pd.concat(pieces, ignore_index=True).sort_values("time", kind="stable")
        observations = observations.drop_duplicates("wind_code", keep="last").copy()
        observations["instrument_id"] = observations["wind_code"].str[-2:].str.lower() + "." + observations["wind_code"].str[:6]
        clock = observations.pop("time").astype(str).str.zfill(9)
        local_times = pd.to_datetime(trading_day + " " + clock, format="%Y-%m-%d %H%M%S%f")
        observations["event_at"] = local_times.dt.tz_localize("Asia/Shanghai")
        observations["trade_date"] = trading_day
        observations["snapshot_type"] = label
        observations = observations.drop(columns=["date", "wind_code"])
        observations[PRICES + QUOTE_PRICES] = observations[PRICES + QUOTE_PRICES] / 10_000.0
        mid = (observations["ask_px1"] + observations["bid_px1"]) / 2
        spread = observations["ask_px1"] - observations["bid_px1"]
        observations["spread_bps"] = spread.mul(10_000).div(mid).where(
            observations["bid_px1"].gt(0) & spread.ge(0))
        bid = observations[[f"bid_vol{i}" for i in range(1, 11)]].sum(axis=1, min_count=10)
        ask = observations[[f"ask_vol{i}" for i in range(1, 11)]].sum(axis=1, min_count=10)
        observations["depth_imbalance"] = (bid - ask) / (bid + ask).where((bid + ask).gt(0))
        available.append(observations)
    if not available:
        raise ValueError(f"No closing stock quotes for {day}")
    return pd.concat(available, ignore_index=True).sort_values(["instrument_id", "snapshot_type"])


def materialize(day: str, expected_bytes: int, output: Path) -> None:
    partition = output / "book" / f"date={day}"
    partition.mkdir(parents=True, exist_ok=True)
    parquet = partition / "data.parquet"
    provenance = partition / "source.json"
    if provenance.is_file() and parquet.is_file() and json.loads(provenance.read_text())["sha256"] == sha256(parquet):
        return
    with TemporaryDirectory(prefix="a-share-book-") as temporary:
        raw = Path(temporary) / "quote.parquet"
        meta = fetch(BASE_URL + quote(f"{day}/行情.parquet"), raw, expected_bytes)
        print(f"{day} quotes downloaded: {meta['source_bytes']:,} bytes", flush=True)
        frame = snapshot_table(raw, day)
    staged = parquet.with_suffix(".tmp.parquet")
    frame.to_parquet(staged, compression="zstd", index=False)
    staged.replace(parquet)
    meta.update(trade_date=day, rows=len(frame), instruments=int(frame["instrument_id"].nunique()),
                snapshots={k: int(v) for k, v in frame["snapshot_type"].value_counts().items()},
                sha256=sha256(parquet), fetched_at_utc=datetime.now(timezone.utc).isoformat())
    provenance.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{day}: {len(frame):,} snapshots, {meta['instruments']:,} stock codes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "a_share_full")
    parser.add_argument("--refresh-catalog", action="store_true", help="reload the vendor conversion manifest")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dates", type=date.fromisoformat, nargs="+")
    selection.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    args = parser.parse_args()
    if args.start is not None and (args.end is None or args.end < args.start):
        parser.error("--start requires an --end on or after the start")
    args.output.mkdir(parents=True, exist_ok=True)
    ledger_file = args.output / "book_archive_manifest.parquet"
    if args.refresh_catalog or not ledger_file.exists():
        staged = ledger_file.with_suffix(".tmp.parquet")
        fetch(BASE_URL + "manifests.parquet", staged)
        staged.replace(ledger_file)
    streams = {"quote": "行情", "order": "逐笔委托", "trade": "逐笔成交"}
    sizes = {f"streams_{name}_parquet_bytes": f"{stream}_source_bytes" for stream, name in streams.items()}
    ledger = pd.read_parquet(ledger_file, columns=["date", *sizes, "gates_all_green"]).rename(columns=sizes)
    ledger = ledger.loc[ledger["gates_all_green"].eq(True)].set_index("date")
    if args.dates:
        days = sorted({value.strftime("%Y%m%d") for value in args.dates})
        if set(days) - set(ledger.index):
            parser.error(f"Dates missing from the Level-2 archive ledger: {sorted(set(days) - set(ledger.index))}")
    else:
        first, last = (value.strftime("%Y%m%d") for value in (args.start, args.end))
        days = sorted(day for day in ledger.index if first <= day <= last)
        if not days:
            parser.error("No archive dates in requested range")
    for day in days:
        materialize(day, int(ledger.loc[day, "quote_source_bytes"]), args.output)
    records = []
    for path in sorted((args.output / "book").glob("date=*/source.json")):
        item = json.loads(path.read_text())
        records.append({"date": item["trade_date"], "local_rows": item["rows"],
                        "local_securities": item["instruments"],
                        "local_part": str(path.parent.relative_to(args.output) / "data.parquet")})
    coverage = ledger.reset_index().merge(pd.DataFrame(records), on="date", how="left", validate="one_to_one")
    for stream, name in streams.items():
        coverage[f"{stream}_source_url"] = coverage["date"].map(lambda day: BASE_URL + quote(f"{day}/{name}.parquet"))
    coverage.to_csv(args.output / "book_coverage.csv", index=False)


if __name__ == "__main__":
    main()
