"""Validate a closing-auction sample against the current official daily close."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import fsspec
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from sample_level2_archive import BASE_URL, RANGE_HEADERS, SYMBOLS


AUCTION_TIME = 150000000
COLUMNS = ["wind_code", "time", "trade_code", "price", "volume"]


def capture(day: str) -> tuple[list[dict], dict]:
    url = BASE_URL + quote(f"{day.replace('-', '')}/逐笔成交.parquet")
    with requests.get(url, headers={**RANGE_HEADERS, "Range": "bytes=0-7"}, timeout=(10, 30), stream=True) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.content.startswith(b"PAR1"):
            raise ValueError(f"Archive does not support Parquet byte ranges: {day}")
        size = int(response.headers["Content-Range"].split("/")[-1])
        etag = response.headers.get("ETag")
    headers = {**RANGE_HEADERS, "If-Match": etag} if etag else RANGE_HEADERS
    archive = fsspec.filesystem("http", headers=headers)
    with archive.open(url, size=size, block_size=65_536, cache_type="bytes") as remote:
        source = pq.ParquetFile(remote)
        key = source.schema_arrow.names.index("wind_code")
        n = source.metadata.num_row_groups

        @lru_cache(maxsize=None)
        def bounds(index: int) -> tuple[str, str]:
            stats = source.metadata.row_group(index).column(key).statistics
            if stats is not None and stats.has_min_max:
                return stats.min.upper(), stats.max.upper()
            group = source.read_row_group(index, columns=["wind_code"], use_threads=False)
            result = pc.min_max(pc.ascii_upper(group["wind_code"])).as_py()
            return result["min"], result["max"]

        groups = set()
        for symbol in SYMBOLS:
            # The recent archive clusters near each symbol, sometimes spanning adjacent groups.
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                if bounds(mid)[1] < symbol:
                    lo = mid + 1
                else:
                    hi = mid
            groups.update(index for index in range(max(lo - 3, 0), min(lo + 4, n))
                          if bounds(index)[0] <= symbol <= bounds(index)[1])
        tape = source.read_row_groups(sorted(groups), columns=COLUMNS, use_threads=False)
    tape = tape.filter(pc.and_(pc.is_in(pc.ascii_upper(tape["wind_code"]), value_set=pa.array(SYMBOLS)),
                              pc.equal(tape["time"], AUCTION_TIME))).to_pandas()
    daily = pq.read_table(ROOT / f"data/a_share_full/daily/year={day[:4]}/data.parquet",
                          columns=["instrument_id", "close"],
                          filters=[("trade_date", "=", day), ("trade_status", "=", 1)]).to_pandas()
    closes = daily.set_index("instrument_id")["close"]
    rows = []
    omitted = {}
    for symbol in SYMBOLS:
        ticker, exchange = symbol.lower().split(".")
        instrument = f"{exchange}.{ticker}"
        execution_codes = {"f", "0"} if exchange == "sz" else {"0x00", "0"}
        trades = tape.loc[tape["wind_code"].str.upper().eq(symbol) & tape["price"].gt(0) & tape["volume"].gt(0)
                          & tape["trade_code"].str.lower().isin(execution_codes)]
        prices = trades["price"].unique()
        if len(prices) != 1 or instrument not in closes:
            omitted[instrument] = f"{len(prices)} distinct closing execution prices"
            continue
        official = closes[instrument]
        scaled = [float(price) for price in (prices[0], prices[0] / 10_000) if abs(price - official) < 0.005]
        if len(scaled) != 1:
            omitted[instrument] = "Closing execution did not reconcile to the official close"
            continue
        rows.append({"instrument_id": instrument, "trade_date": day, "auction": scaled[0],
                     "matching_trade_records": len(trades)})
    print(f"{day}: validated {len(rows)} auction prices", flush=True)
    return rows, {"trade_date": day, "source_url": url, "etag": etag, "source_bytes": size,
                  "sampled_row_groups": sorted(groups), "omitted": omitted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.dates)) != len(args.dates):
        parser.error("Expected a new output directory and unique dates")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(capture, args.dates))
    rows = [row for daily, _ in results for row in daily]
    if not rows:
        raise RuntimeError("No auction prices passed validation")
    args.output.mkdir(parents=True)
    output = args.output / "auction_prices.parquet"
    pd.DataFrame(rows).to_parquet(output, index=False)
    (args.output / "manifest.json").write_text(json.dumps({"symbols": SYMBOLS, "clock": AUCTION_TIME,
                                                          "sha256": sha256_file(output),
                                                          "sources": [m for _, m in results]}, indent=2) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
