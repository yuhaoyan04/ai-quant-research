"""Reconcile missing security-days from a public wide Parquet minute archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile
from threading import Lock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import reconcile_bars, restore_odd_lots
from build_minute_qfq import BASE, PRICE, save_json, save_parquet
from download_minute_archive import HUB, inventory
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


REPO = "suncong/ashare_1min"
REVISION = "c05c0da3940e167d689392852e9d490107a2c3e1"
RAW = BASE / "minute_suncong_archive_v1"
OUTPUT = MINUTE_ROOT / "acceptance_candidates/suncong"
ALIASES = BASE / "minute_alt_zip_v1/exchange_aliases/bse_historical_codes.csv"
TIMESTAMP = "__index_level_0__"
START, END = pd.Timestamp("2018-01-02"), pd.Timestamp("2026-03-26")


def source_range(session: requests.Session, folder: Path, item: dict, start: int, size: int,
                 gate: Lock) -> bytes:
    end = start + size - 1
    if start < 0 or size < 1 or end >= item["bytes"]:
        raise ValueError("Parquet byte range is outside the published file")
    target = folder / f"{start}-{size}.bin"
    receipt = target.with_suffix(".json")
    if receipt.is_file() and target.is_file():
        info = json.loads(receipt.read_text())
        data = target.read_bytes()
        if (info["file_sha256"] == item["sha256"] and len(data) == size
                and hashlib.sha256(data).hexdigest() == info["range_sha256"]):
            return data
    url = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/{item['path']}"
    for attempt in range(3):
        try:
            with gate:
                time.sleep(1.5)
            with session.get(url, params={"download": "true", "range": f"{start}-{size}"},
                             headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                             stream=True, timeout=(12, 45)) as response:
                response.raise_for_status()
                actual = response.headers.get("Content-Range")
                if response.status_code != 206 or actual != f"bytes {start}-{end}/{item['bytes']}":
                    raise ValueError(f"Unexpected range response for {item['path']}: {actual}")
                data = response.content
                if len(data) != size:
                    raise ValueError(f"Truncated range for {item['path']}")
            break
        except requests.RequestException as error:
            if attempt == 2 or getattr(error.response, "status_code", 0) in (401, 403, 404, 410):
                raise
            time.sleep(2 ** attempt)
    temp = target.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(target)
    save_json(receipt, {"file_sha256": item["sha256"], "offset": start, "length": size,
                        "range_sha256": hashlib.sha256(data).hexdigest()})
    return data


def read_field(field: str, request: pd.DataFrame, raw: Path, item: dict, gate: Lock) -> pd.DataFrame:
    folder = raw / "ranges" / field
    folder.mkdir(parents=True, exist_ok=True)
    size = item["bytes"]
    with requests.Session() as session, TemporaryFile() as file:
        tail = source_range(session, folder, item, size - 8, 8, gate)
        footer_length, magic = struct.unpack("<I4s", tail)
        if magic != b"PAR1" or not 0 < footer_length < min(size - 12, 64 << 20):
            raise ValueError(f"Invalid Parquet footer for {field}")
        footer_offset = size - footer_length - 8
        footer = source_range(session, folder, item, footer_offset, footer_length, gate)
        file.write(b"PAR1")
        file.seek(footer_offset)
        file.write(footer + tail)
        file.flush()
        metadata = pq.read_metadata(file)
        names = metadata.schema.names
        if metadata.num_row_groups != 1 or TIMESTAMP not in names or len(names) != len(set(names)):
            raise ValueError(f"Unexpected Parquet layout for {field}")
        cols = sorted(set(request["archive_code"]) & set(names))
        if not cols:
            return pd.DataFrame(columns=["timestamp", "archive_code", field])
        cols.append(TIMESTAMP)
        row_group = metadata.row_group(0)
        for col in cols:
            entry = row_group.column(names.index(col))
            start = entry.dictionary_page_offset if entry.has_dictionary_page else entry.data_page_offset
            length = entry.total_compressed_size
            if start < 4 or start + length > footer_offset:
                raise ValueError(f"Invalid column boundaries for {field} {col}")
            data = source_range(session, folder, item, start, length, gate)
            file.seek(start)
            file.write(data)
        file.flush()
        table = pq.ParquetFile(file, metadata=metadata, page_checksum_verification=True).read(columns=cols)
        timestamps = table[TIMESTAMP].to_numpy().astype("datetime64[D]")
        target = request["trade_date"].to_numpy(dtype="datetime64[D]")
        frame = table.filter(pa.array(np.isin(timestamps, target))).to_pandas()
        if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique or frame.index.tz is not None:
            raise ValueError(f"Invalid exchange timestamp index in {field}")
        frame.index.name = "timestamp"
        frame.columns.name = "archive_code"
        values = frame.stack(future_stack=True).dropna().rename(field).reset_index()
        values["trade_date"] = values["timestamp"].dt.normalize().astype(request["trade_date"].dtype)
        return values.merge(request[[*DAY_KEYS, "archive_code"]], on=["trade_date", "archive_code"],
                            validate="many_to_one").drop(columns="archive_code")


def load_request(path: Path, daily: Path) -> pd.DataFrame:
    plan = pd.read_parquet(path, columns=DAY_KEYS).drop_duplicates()
    plan = plan.loc[plan["trade_date"].between(START, END)]
    fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
    tables = []
    for year, requested in plan.groupby(plan["trade_date"].dt.year):
        reference = pd.read_parquet(daily / f"daily/year={year}/data.parquet", columns=fields,
                                    filters=[("instrument_id", "in", requested["instrument_id"].unique().tolist())])
        reference["trade_date"] = reference["trade_date"].astype(plan["trade_date"].dtype)
        tables.append(requested.merge(reference, on=DAY_KEYS, validate="one_to_one"))
    quotes = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=fields)
    aliases = pd.read_csv(ALIASES, parse_dates=["last_trade_date"])
    quotes = quotes.merge(aliases, on="instrument_id", how="left", validate="many_to_one")
    identifier = quotes["historical_code"].where(quotes["trade_date"].le(quotes["last_trade_date"]),
                                                 quotes["instrument_id"])
    quotes["archive_code"] = identifier.str[3:]
    if quotes.duplicated(["archive_code", "trade_date"]).any():
        raise ValueError("Stock codes collide in the public archive")
    return quotes


def build(missing: Path, raw: Path, output: Path, daily: Path, *, fix_zero_lots: bool = False) -> dict:
    record = raw / "inventory.json"
    source = {"repo": REPO, "revision": REVISION, "byte_ranges": True}
    if not record.exists():
        files = inventory(REPO, REVISION, [""], ".parquet")
        save_json(record, {"source": source, "files": files})
    metadata = json.loads(record.read_text())
    if metadata["source"] != source:
        raise ValueError("Raw archive uses a different source revision")
    files = {item["path"]: item for item in metadata["files"] if item["sha256"]}
    reference = load_request(missing, daily)
    request_id = sha256_file(missing)
    status = output / "progress.json"
    if status.is_file():
        prior = json.loads(status.read_text())
        if prior["request_sha256"] != request_id or prior.get("restore_zero_lots", False) != fix_zero_lots:
            raise ValueError("The request or lot settings changed for this output directory")
    counts = {"source_revision": REVISION, "request_sha256": request_id,
              "requested_stock_days": len(reference), "matched_stock_days": 0, "accepted_stock_days": 0,
              "restore_zero_lots": fix_zero_lots, "zero_lot_rows_restored": 0}
    gate = Lock()

    def get(field: str, request: pd.DataFrame) -> pd.DataFrame:
        return read_field(field, request, raw, files[f"{field}.parquet"], gate)

    save_json(status, {"state": "checking_volume_and_amount", **counts})
    with ThreadPoolExecutor(max_workers=3) as pool:
        if len(reference):
            keys = [*DAY_KEYS, "timestamp"]
            volume, amount = pool.map(lambda field: get(field, reference), ("volume", "amount"))
            trades = volume.merge(amount, on=keys, how="outer", validate="one_to_one")
            totals = trades.groupby(DAY_KEYS)[["volume", "amount"]].sum(min_count=1)
            fraction = totals.div(reference.set_index(DAY_KEYS)[["volume", "amount"]])
            candidates = fraction.sub(1).abs().le(0.005).all(axis=1)
            eligible = reference.merge(candidates[candidates].rename("daily_totals_match"), on=DAY_KEYS)
            counts["daily_totals_compatible"] = len(eligible)
            save_json(status, {"state": "checking_prices", **counts})
            if len(eligible):
                bars = trades.merge(eligible[DAY_KEYS], on=DAY_KEYS, validate="many_to_one")
                for prices in pool.map(lambda field: get(field, eligible), PRICE):
                    bars = bars.merge(prices, on=keys, how="outer", validate="one_to_one")
                bars = bars.rename(columns={"volume": "shares"})
                placeholders = (bars[PRICE].fillna(0).eq(0).all(axis=1) & bars["shares"].fillna(0).eq(0)
                                & bars["amount"].fillna(0).eq(0))
                bars = bars.loc[~placeholders].copy()
                if fix_zero_lots:
                    beijing = bars["instrument_id"].str.startswith("bj.")
                    original = bars.loc[beijing, "shares"]
                    restored = restore_odd_lots(bars.loc[beijing])
                    counts["zero_lot_rows_restored"] = int(restored.ne(original).where(original.notna(), False).sum())
                    bars.loc[beijing, "shares"] = restored
                aligned, endpoints, matched = reconcile_bars(bars, eligible, 1, sparse=False)
                counts.update(matched_stock_days=matched, accepted_stock_days=len(endpoints))
                for (year, ticker), part in aligned.groupby([aligned["trade_date"].dt.year, "instrument_id"]):
                    dest = output / f"year={year}" / ticker
                    witness = endpoints.merge(part[DAY_KEYS].drop_duplicates(), on=DAY_KEYS, validate="one_to_one")
                    save_parquet(dest / "bars.parquet", part)
                    save_parquet(dest / "endpoints.parquet", witness)
                    save_json(dest / "manifest.json", {**source, "request_sha256": request_id, "rows": len(part),
                                                        "restore_zero_lots": fix_zero_lots,
                                                        "input_digest": sha256_file(dest / "bars.parquet")})
    save_json(status, {"state": "pass_finished", **counts})
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--daily", type=Path, default=MINUTE_ROOT)
    parser.add_argument("--restore-zero-lots", action="store_true")
    args = parser.parse_args()
    output = args.output or (OUTPUT.with_name("suncong_odd_lots") if args.restore_zero_lots else OUTPUT)
    args.raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.raw / ".download.lock"), exclusive_lock(output / ".build.lock"):
        print(build(args.missing, args.raw, output, args.daily, fix_zero_lots=args.restore_zero_lots), flush=True)
