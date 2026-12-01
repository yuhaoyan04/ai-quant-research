"""Read two equities from one day of the ModelScope Level-2 research archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests


BASE_URL = ("https://www.modelscope.cn/datasets/venvoo/"
            "china-a-share-l2-level2-limit-order-book-tick-data/resolve/master/")
DAY = "20240102"
SYMBOLS = ("000001.SZ", "600519.SH")
STREAMS = ("行情", "逐笔委托", "逐笔成交")
RANGE_HEADERS = {"Accept-Encoding": "identity"}
MAX_GROUP_BYTES = 180_000_000


def sample_stream(stream: str, output: Path) -> dict:
    import fsspec

    url = BASE_URL + quote(f"{DAY}/{stream}.parquet")
    with requests.get(url, headers={**RANGE_HEADERS, "Range": "bytes=-8"},
                      timeout=(10, 40), stream=True) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.content.endswith(b"PAR1"):
            raise ValueError(f"Expected a Parquet byte-range response for {stream}")
        source_bytes = int(response.headers["Content-Range"].split("/")[-1])
        etag = response.headers["ETag"]
        # Keep the public, content-addressed object path, which has no signed query.
        object_url = response.url
    with fsspec.open(object_url, block_size=65536, cache_type="bytes",
                     headers={**RANGE_HEADERS, "If-Match": etag}) as remote:
        source = pq.ParquetFile(remote)
        metadata = source.metadata
        key_index = source.schema_arrow.names.index("wind_code")
        groups = []
        for index in range(metadata.num_row_groups):
            stats = metadata.row_group(index).column(key_index).statistics
            if stats is None or not stats.has_min_max or any(
                stats.min.upper() <= symbol <= stats.max.upper() for symbol in SYMBOLS
            ):
                groups.append(index)
        compressed_bytes = sum(
            group.column(column).total_compressed_size
            for index in groups
            for group in [metadata.row_group(index)]
            for column in range(group.num_columns)
        )
        if compressed_bytes > MAX_GROUP_BYTES:
            raise ValueError(f"Projected {stream} row-group download exceeds the sample budget")
        candidates = source.read_row_groups(groups, use_threads=False)
    keys = pc.ascii_upper(candidates["wind_code"])
    sample = candidates.filter(pc.is_in(keys, value_set=pa.array(SYMBOLS)))
    if sample.num_rows == 0:
        raise ValueError(f"No requested symbols in {stream}")
    if set(map(str.upper, sample["wind_code"].unique().to_pylist())) != set(SYMBOLS):
        raise ValueError(f"Incomplete two-security sample in {stream}")
    target = output / f"{DAY}_{stream}_sample.parquet"
    temp = target.with_suffix(".tmp.parquet")
    pq.write_table(sample, temp, compression="zstd")
    temp.replace(target)
    return {
        "stream": stream, "source_url": url, "source_object": object_url.split("?", 1)[0],
        "source_etag": etag, "source_bytes": source_bytes, "source_rows": metadata.num_rows,
        "read_row_groups": groups, "selected_row_group_bytes": compressed_bytes,
        "sample_rows": sample.num_rows, "sample_securities": sample["wind_code"].unique().to_pylist(),
        "file": target.name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "intraday_pilot" / "level2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(STREAMS)) as pool:
        streams = list(pool.map(lambda stream: sample_stream(stream, args.output), STREAMS))
    metadata = {"day": DAY, "symbols": SYMBOLS, "pulled_at_utc": datetime.now(timezone.utc).isoformat(),
                "streams": streams}
    (args.output / "sample_manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for info in streams:
        print(f"{info['stream']}: {info['sample_rows']:,} sample rows, {info['selected_row_group_bytes']:,} compressed candidate bytes")


if __name__ == "__main__":
    main()
