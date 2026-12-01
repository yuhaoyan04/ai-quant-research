"""Read only the requested securities from a pinned annual one-minute ZIP archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import quote
from zlib import crc32

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from build_intraday_5m_qfq import DAY_KEYS, META, MINUTE_ROOT
from build_minute_fallback_5m import confirmed_history_gaps, indexed, reconcile_bars, restore_odd_lots
from build_minute_qfq import BASE, save_json, save_parquet, save_partition_error
from download_minute_archive import HUB, inventory
from quant_research.forward_data import exclusive_lock


REPO = "wind17/china-a-share-zip"
REVISION = "ca4c51770f1fafb40317cc35bfd92e7c2be17827"
ARCHIVE = BASE / "minute_alt_zip_v1"
OUTPUT = MINUTE_ROOT / "minute/source=fallback_1m"
CSV_FIELDS = {"股票代码": "instrument_id", "k线结束时间": "timestamp", "开盘价": "open", "收盘价": "close",
              "最高价": "high", "最低价": "low", "成交量": "shares", "成交额": "amount"}


class RangeFile(io.RawIOBase):
    def __init__(self, item: dict, session: requests.Session) -> None:
        self.url = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/{quote(item['path'])}"
        self.size = item["bytes"]
        self.session = session
        self.position = self.start = 0
        self.block = b""

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, count: int = -1) -> bytes:
        end = min(self.position + count, self.size) if count >= 0 else self.size
        if end <= self.position:
            return b""
        if not (self.start <= self.position and end <= self.start + len(self.block)):
            stop = min(self.size, max(end, self.position + 2**20))
            if stop - self.position > 16 * 2**20:
                raise ValueError("Archive member exceeds the expected range size")
            for attempt in range(3):
                time.sleep(1.5)
                try:
                    with self.session.get(self.url, headers={"Range": f"bytes={self.position}-{stop-1}",
                                          "Accept-Encoding": "identity"}, stream=True, timeout=(8, 45)) as response:
                        if response.status_code == 429:
                            delay = response.headers.get("Retry-After", "")
                            time.sleep(max(1.5, int(delay)) if delay.isdigit() else 60)
                            continue
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != (
                                f"bytes {self.position}-{stop-1}/{self.size}"):
                            raise ValueError("Unexpected ZIP byte range")
                        block = response.content
                    if len(block) != stop - self.position:
                        raise OSError("Incomplete ZIP byte range")
                    self.start, self.block = self.position, block
                    break
                except (requests.RequestException, OSError):
                    if attempt == 2:
                        raise
            else:
                raise OSError("ZIP source is rate limited")
        result = self.block[self.position-self.start:end-self.start]
        self.position = end
        return result


def normalized_csv(data: bytes, quotes: pd.DataFrame, historical_code: str | None = None, *,
                   allow_daily_difference: bool = False
                   ) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    headerless = re.match(rb"(?i)(?:sh|sz|bj)\d{6},\d{4}-\d\d-\d\d ", data) is not None
    format_options = {"header": None, "names": [*CSV_FIELDS, "年份"]} if headerless else {}
    bars = pd.read_csv(io.BytesIO(data), encoding="gb18030", usecols=CSV_FIELDS.keys(),
                       dtype={"股票代码": str}, **format_options).rename(columns=CSV_FIELDS)
    bars["instrument_id"] = bars["instrument_id"].str[:2].str.lower() + "." + bars["instrument_id"].str[2:]
    if historical_code is not None:
        if not bars["instrument_id"].eq(historical_code).all() or quotes["instrument_id"].nunique() != 1:
            raise ValueError("Archive member does not match the verified historical instrument code")
        bars["instrument_id"] = quotes["instrument_id"].iloc[0]
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], format="%Y-%m-%d %H:%M:%S")
    bars["trade_date"] = bars["timestamp"].dt.normalize().astype(quotes["trade_date"].dtype)
    bars = bars.loc[indexed(bars).isin(indexed(quotes))]
    grouped = bars.groupby(DAY_KEYS)["shares"].sum()
    ratio = grouped / quotes.set_index(DAY_KEYS)["volume"]
    scale = max((1, 100), key=lambda value: (ratio.mul(value).sub(1).abs().le(0.005)).sum())
    positive = ratio.dropna().loc[lambda values: values.gt(0)]
    if allow_daily_difference and not positive.empty and not ratio.mul(scale).sub(1).abs().le(0.005).any():
        scale = min((1, 100), key=lambda value: np.log(positive.mul(value)).abs().median())
    bars = bars.assign(shares=bars["shares"] * scale)
    if (historical_code and historical_code.startswith("bj.")) or (allow_daily_difference and bars["instrument_id"].str.startswith("bj.").all()):
        bars["shares"] = restore_odd_lots(bars)
    adjusted, audit, found = reconcile_bars(bars, quotes, 1, sparse=False,
                                          allow_daily_difference=allow_daily_difference)
    return adjusted, audit, found, scale


def build_year(item: dict, quotes: pd.DataFrame, year: int, session: requests.Session, totals: dict, output: Path,
               aliases: dict[str, str], *, local_relaxed: bool = False) -> None:
    with RangeFile(item, session) as handle, zipfile.ZipFile(handle) as source:
        members = {entry.filename: entry for entry in source.infolist()}
        for ticker, target in quotes.groupby("instrument_id", sort=True):
            source_code = aliases.get(ticker, ticker)
            member = f"{year}/{source_code.replace('.', '')}.csv"
            if member not in members:
                continue
            info = members[member]
            digest_input = REVISION + target[DAY_KEYS].to_csv(index=False)
            if source_code != ticker:
                digest_input += member
            request = hashlib.sha256(digest_input.encode()).hexdigest()
            dest = output / f"year={year}" / ticker / request[:16]
            raw = ARCHIVE / f"year={year}" / f"{source_code}.csv"
            try:
                data = raw.read_bytes() if raw.is_file() else b""
                if len(data) != info.file_size or crc32(data) != info.CRC:
                    if local_relaxed:
                        continue
                    data = source.read(info)
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    staging = raw.with_suffix(".csv.tmp")
                    staging.write_bytes(data)
                    staging.replace(raw)
                bars, audit, found, scale = normalized_csv(data, target, aliases.get(ticker),
                                                          allow_daily_difference=local_relaxed)
            except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                save_partition_error(dest / "error.json", request, f"{type(exc).__name__}: {exc}")
                totals["failed_partitions"] += 1
                continue
            totals["candidate_stock_days"] += found
            totals["accepted"] += len(audit)
            if audit.empty:
                continue
            save_parquet(dest / "bars.parquet", bars)
            save_parquet(dest / "endpoints.parquet", audit)
            save_json(dest / "manifest.json", {"input_digest": request, "source_revision": REVISION,
                      "archive_sha256": item["sha256"], "member": member, "member_crc32": info.CRC,
                      "raw_sha256": hashlib.sha256(data).hexdigest(), "volume_multiplier": scale,
                      "odd_lot_rule_applied": source_code != ticker and source_code.startswith("bj."),
                      "matched_stock_days": len(audit)})
            (dest / "error.json").unlink(missing_ok=True)
            print(year, ticker, len(audit), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--missing", type=Path)
    group.add_argument("--confirmed-year", type=int, choices=range(2010, 2027))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repair-history", action="store_true", help="try pre-2022 dates and Beijing stocks")
    parser.add_argument("--historical-aliases", type=Path, help="CSV with instrument_id, historical_code and last_trade_date")
    parser.add_argument("--local-relaxed", action="store_true", help="verify cached members and retain daily differences")
    args = parser.parse_args()
    if args.repair_history and (args.missing is None or args.output == OUTPUT):
        parser.error("Historical repairs need a backlog and a separate output directory")
    if args.historical_aliases and (args.missing is None or args.output == OUTPUT):
        parser.error("Historical aliases need a backlog and a separate output directory")
    if args.local_relaxed and (args.missing is None or args.output == OUTPUT):
        parser.error("Relaxed rechecks need a backlog and a separate output directory")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output / ".build.lock"), requests.Session() as session:
        manifest = ARCHIVE / "inventory.json"
        if not manifest.is_file():
            save_json(manifest, {"repo": REPO, "revision": REVISION, "files": inventory(REPO, REVISION, [""], ".zip")})
        entries = {int(item["path"][:4]): item for item in json.loads(manifest.read_text())["files"]}
        fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
        targets = pd.read_parquet(args.missing, columns=DAY_KEYS) if args.missing else None
        aliases = {}
        if args.historical_aliases:
            mapping = pd.read_csv(args.historical_aliases, parse_dates=["last_trade_date"])
            mapping = mapping[["instrument_id", "historical_code", "last_trade_date"]]
            valid = (mapping["instrument_id"].str.fullmatch(r"(?:sh|sz|bj)\.\d{6}")
                     & mapping["historical_code"].str.fullmatch(r"(?:sh|sz|bj)\.\d{6}")
                     & mapping["instrument_id"].str[:2].eq(mapping["historical_code"].str[:2])
                     & mapping["last_trade_date"].notna())
            if not valid.all() or mapping["instrument_id"].duplicated().any() or mapping["historical_code"].duplicated().any():
                raise ValueError("Historical alias mappings must contain unique instrument codes from the same exchange")
            aliases = mapping.set_index("instrument_id")["historical_code"].to_dict()
            targets = targets.merge(mapping, on="instrument_id", how="inner", validate="many_to_one")
            targets = targets.loc[targets["trade_date"].le(targets["last_trade_date"]), DAY_KEYS]
        progress = args.output / (f"{args.missing.stem}_progress.json" if args.missing else f"history_{args.confirmed_year}.json")
        if targets is not None:
            targets = targets[targets["trade_date"].dt.year.isin(entries)]
            if args.repair_history:
                targets = targets.loc[targets["trade_date"].dt.year.lt(2022) | targets["instrument_id"].str.startswith("bj.")]
        years = [args.confirmed_year] if targets is None else sorted(targets["trade_date"].dt.year.unique())
        existing = [pd.read_parquet(path.parent / "endpoints.parquet", columns=DAY_KEYS)
                    for path in args.output.glob("year=*/**/manifest.json")]
        present = indexed(pd.concat(existing, ignore_index=True)) if existing else None
        totals = {"requested": 0, "candidate_stock_days": 0, "accepted": 0, "failed_partitions": 0}
        for year in years:
            daily = pq.ParquetFile(MINUTE_ROOT / f"daily/year={year}/data.parquet").read(columns=fields).to_pandas(date_as_object=False)
            keys = confirmed_history_gaps(daily) if targets is None else targets[targets["trade_date"].dt.year.eq(year)]
            if present is not None:
                keys = keys.loc[~indexed(keys).isin(present)]
            quotes = daily.loc[indexed(daily).isin(indexed(keys))]
            totals["requested"] += len(quotes)
            if not quotes.empty:
                try:
                    build_year(entries[year], quotes, year, session, totals, args.output, aliases,
                               local_relaxed=args.local_relaxed)
                except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                    save_partition_error(args.output / f"year={year}/error.json", entries[year]["sha256"], str(exc))
                    totals["failed_partitions"] += 1
            save_json(progress, {**totals, "state": "running", "last_year": int(year)})
        save_json(progress, {**totals, "state": "pass_finished"})
        print(totals, flush=True)


if __name__ == "__main__":
    main()
