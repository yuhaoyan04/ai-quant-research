"""Export the frozen historical and refreshed A-share daily lake as annual Parquet."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quant_research.ingest import ROOT, Lake


START = "2006-01-01"
CUTOFF = "2026-09-30"
STOCK = re.compile(r"(?:sh\.(?:60|68)\d{4}|sz\.(?:00|30)\d{4}|bj\.(?:[48]\d{5}|92\d{4}))\Z")
VALUE_COLUMNS = ["open", "high", "low", "close", "pre_close", "amount", "turn", "pct_chg",
                 "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "vwap_est", "float_shares_est"]
SCHEMA = pa.schema([
    ("instrument_id", pa.string()), ("security_id", pa.string()), ("trade_date", pa.string()),
    ("available_date", pa.string()), ("ticker_at_trade_date", pa.string()), ("source", pa.string()),
    *((field, pa.float64()) for field in VALUE_COLUMNS),
    ("volume", pa.int64()), ("adjustflag", pa.string()), ("trade_status", pa.int8()),
    ("is_st", pa.int8()), ("quality_status", pa.string()), ("quality_flags", pa.string()),
])


def partitions(lake: Lake, name: str) -> dict[str, Path]:
    return {
        path.parent.name.removeprefix("key=").replace("_", "."): path
        for path in sorted((lake.curated / name).glob("key=*/data.parquet"))
    }


def normalized(table: pa.Table, source: str) -> pa.Table:
    arrays = []
    for field in SCHEMA:
        name = field.name
        if name == "source":
            values = (table["vendor_source"].cast(field.type) if "vendor_source" in table.column_names
                      else pa.repeat(pa.scalar(source), len(table)))
        elif name == "security_id":
            tickers = table["instrument_id"]
            values = pc.if_else(pc.equal(tickers, "sz.302132"), "sz.300114", tickers).cast(field.type)
        elif name == "ticker_at_trade_date" and name not in table.column_names:
            values = pc.utf8_slice_codeunits(table["instrument_id"], 3)
        elif name in ("vwap_est", "float_shares_est"):
            if ("amount" if name == "vwap_est" else "turn") not in table.column_names:
                values = pa.nulls(len(table), type=field.type)
            else:
                volume = table["volume"].cast(pa.float64())
                numerator, denominator = ((table["amount"].cast(pa.float64()), volume) if name == "vwap_est"
                                          else (pc.multiply(volume, 100), table["turn"].cast(pa.float64())))
                positive = pc.and_(pc.greater(numerator, 0), pc.greater(denominator, 0))
                values = pc.if_else(positive, pc.divide(numerator, denominator), None)
        elif name in table.column_names:
            values = table[name].cast(field.type)
        else:
            values = pa.nulls(len(table), type=field.type)
        arrays.append(values)
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def annual_slices(table: pa.Table):
    years = pc.utf8_slice_codeunits(table["trade_date"], 0, 4).to_numpy()
    boundaries = np.r_[0, np.flatnonzero(years[1:] != years[:-1]) + 1, len(years)]
    for first, last in zip(boundaries[:-1], boundaries[1:], strict=True):
        if first < last:
            yield years[first], table.slice(int(first), int(last - first))


def historical_security(item: tuple[str, Path], end: str = CUTOFF) -> pa.Table:
    code, path = item
    data = pq.ParquetFile(path).read()
    dates = data["trade_date"].to_numpy()
    if len(dates) and (pd.isna(dates).any() or (dates[1:] <= dates[:-1]).any()):
        data = data.sort_by("trade_date")
        ordered = data["trade_date"].to_numpy()
        if pd.isna(ordered).any() or (ordered[1:] <= ordered[:-1]).any():
            raise ValueError(f"Invalid historical daily key: {path}")
    if not pc.all(pc.equal(data["instrument_id"], code)).as_py():
        raise ValueError(f"Historical partition contains a different security: {path}")
    data = data.filter(pc.and_(pc.greater_equal(data["trade_date"], START),
                               pc.less_equal(data["trade_date"], end)))
    return normalized(data, "baostock_history")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def reference_exports(history: Lake, incoming: Lake, output: Path, end: str) -> dict:
    result = {}
    for name in ("security_snapshot", "industry_snapshot_baostock"):
        sources = {**partitions(history, name), **partitions(incoming, name)}
        paths = [path for key, path in sources.items() if key <= end]
        with ThreadPoolExecutor(12) as pool:
            frames = list(pool.map(pd.read_parquet, paths))
        if not frames:
            continue
        frame = pd.concat(frames, ignore_index=True).sort_values(["asof_date", "instrument_id"])
        if frame.duplicated(["asof_date", "instrument_id"]).any():
            raise ValueError(f"Duplicate {name} keys")
        path = output / f"{name}.parquet"
        staged = path.with_suffix(".tmp.parquet")
        frame.to_parquet(staged, compression="zstd", index=False)
        staged.replace(path)
        result[path.name] = {"rows": len(frame), "through": frame["asof_date"].max(), "sha256": digest(path)}

    index_frames = []
    for code in ("sh.000300", "sh.000905", "sh.000852"):
        historic = history.read("daily_bars_validated", code)
        recent = incoming.read("benchmark_daily_bars", code)
        frame = pd.concat([historic, recent], ignore_index=True).drop_duplicates("trade_date", keep="last")
        index_frames.append(frame.loc[frame["trade_date"].le(end)])
    indices = pd.concat(index_frames, ignore_index=True)
    path = output / "benchmark_indices.parquet"
    indices.to_parquet(path, compression="zstd", index=False)
    result[path.name] = {"rows": len(indices), "through": indices["trade_date"].max(), "sha256": digest(path)}
    return result


def overlap_audit(frozen: pa.Table, market: pa.Table) -> pd.DataFrame:
    keys = ["instrument_id", "trade_date"]
    fields = ["open", "high", "low", "close", "volume", "amount", "turn", "trade_status"]
    left = frozen.select([*keys, *fields]).to_pandas()
    right = market.select([*keys, *fields]).to_pandas()
    compared = left.merge(right, on=keys, how="outer", validate="one_to_one", indicator=True)
    matched = compared["_merge"].eq("both")
    for field in fields:
        old, new = compared[f"{field}_x"], compared[f"{field}_y"]
        different = old.ne(new) & ~(old.isna() & new.isna())
        compared[f"{field}_differs"] = different.where(matched)
    return compared.sort_values(keys)


def build(history: Lake, incoming: Lake, output: Path, end: str) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    market = partitions(incoming, "daily_bars_market_validated")
    calendar = pd.concat([history.read("calendar", "SSE"), incoming.read("calendar", "SSE")])
    calendar = calendar.drop_duplicates("cal_date", keep="last").sort_values("cal_date")
    expected_calendar = set(pd.date_range(START, end).strftime("%Y-%m-%d"))
    missing_calendar = expected_calendar - set(calendar["cal_date"])
    if missing_calendar:
        raise ValueError(f"Calendar has missing natural dates: {sorted(missing_calendar)[:10]}")
    ordered_days = calendar.loc[calendar["is_open"].astype(str).eq("1"), "cal_date"].to_list()
    open_days = set(ordered_days)
    day_lookup = pa.array(ordered_days[:-1], type=pa.string())
    next_days = pa.array(ordered_days[1:], type=pa.string())
    expected = sorted(day for day in open_days if CUTOFF < day <= end)
    history_end = min(end, CUTOFF)
    if end > CUTOFF and (not expected or set(expected) - market.keys() or max(expected) != end):
        raise ValueError(f"Market capture is missing sessions through {end}: {sorted(set(expected) - market.keys())}")
    original = [(code, path) for code, path in partitions(history, "daily_bars_validated").items()
                if STOCK.fullmatch(code)]
    supplements = partitions(incoming, "supplemental_daily_bars")
    source_codes = {code for code, _ in original}
    original.extend((code, path) for code, path in supplements.items() if code not in source_codes)
    if not original:
        raise ValueError("Historical daily lake is empty")
    northern = partitions(incoming, "daily_bars_bse_validated")
    counts: Counter = Counter()
    distinct: set[str] = set()
    coverage: Counter = Counter()
    exchange_coverage: dict[str, Counter] = {market: Counter() for market in ("sh", "sz", "bj")}
    source_counts: Counter = Counter()
    nulls: Counter = Counter()
    writers: dict[str, pq.ParquetWriter] = {}
    overlap_days = sorted(day for day in market if day <= history_end)
    overlap_set = pa.array(overlap_days, type=pa.string())
    frozen_overlap = []

    with TemporaryDirectory(prefix=".build-", dir=output) as temporary:
        stage = Path(temporary)

        def append(year: str, table: pa.Table) -> None:
            trade_dates = table["trade_date"]
            availability = pc.take(next_days, pc.index_in(trade_dates, value_set=day_lookup))
            table = table.set_column(SCHEMA.get_field_index("available_date"), "available_date", availability)
            if year not in writers:
                writers[year] = pq.ParquetWriter(stage / f"{year}.parquet", SCHEMA, compression="zstd")
            writers[year].write_table(table, row_group_size=100_000)
            counts[year] += len(table)
            distinct.update(pc.unique(table["instrument_id"]).to_pylist())
            coverage.update({item["values"]: item["counts"] for item in pc.value_counts(trade_dates).to_pylist()})
            exchange = pc.utf8_slice_codeunits(table["instrument_id"], 0, 2)
            for name, values in exchange_coverage.items():
                dates = pc.filter(trade_dates, pc.equal(exchange, name))
                values.update({item["values"]: item["counts"] for item in pc.value_counts(dates).to_pylist()})
            source_counts.update({item["values"]: item["counts"] for item in pc.value_counts(table["source"]).to_pylist()})
            nulls.update({name: table[name].null_count for name in SCHEMA.names})

        def flush(groups: dict) -> None:
            for year, pieces in sorted(groups.items()):
                append(year, pa.concat_tables(pieces))

        try:
            with ThreadPoolExecutor(12) as pool:
                for first in range(0, len(original), 96):
                    groups: dict[str, list[pa.Table]] = defaultdict(list)
                    for data in pool.map(lambda item: historical_security(item, history_end), original[first:first + 96]):
                        if overlap_days:
                            matching = data.filter(pc.is_in(data["trade_date"], value_set=overlap_set))
                            if len(matching):
                                frozen_overlap.append(matching)
                        for year, values in annual_slices(data):
                            groups[year].append(values)
                    flush(groups)
                    if (first // 96 + 1) % 12 == 0:
                        print(f"Historical securities scanned: {min(first + 96, len(original)):,}/{len(original):,}", flush=True)
            print(f"Frozen history read: {sum(counts.values()):,} rows", flush=True)

            for first in range(0, len(expected), 20):
                groups = defaultdict(list)
                for day in expected[first:first + 20]:
                    data = pq.ParquetFile(market[day]).read()
                    keys = data["instrument_id"].to_pylist()
                    mask = pa.array([STOCK.fullmatch(code) is not None for code in keys])
                    data = normalized(data.filter(mask), "baostock_market")
                    groups[day[:4]].append(data)
                flush(groups)

            groups = defaultdict(list)
            for path in northern.values():
                data = pq.ParquetFile(path).read()
                data = data.filter(pc.less_equal(data["trade_date"], end))
                if not len(data):
                    continue
                vendor = data["vendor_source"][0].as_py()
                for year, values in annual_slices(normalized(data, vendor)):
                    groups[year].append(values)
            flush(groups)
        finally:
            for writer in writers.values():
                writer.close()

        expected_days = {day for day in open_days if START <= day <= end}
        if coverage.keys() != expected_days:
            raise ValueError(f"Daily coverage mismatch: missing={sorted(expected_days - coverage.keys())}, "
                             f"unexpected={sorted(coverage.keys() - expected_days)}")
        files = {}
        for year in sorted(counts):
            staged = stage / f"{year}.parquet"
            destination = output / "daily" / f"year={year}" / "data.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            metadata = {"rows": counts[year], "sha256": digest(staged), "bytes": staged.stat().st_size}
            staged.replace(destination)
            files[str(destination.relative_to(output))] = metadata

    daily_coverage = pd.DataFrame(sorted(coverage.items()), columns=["trade_date", "securities"])
    for exchange, values in exchange_coverage.items():
        daily_coverage[f"{exchange}_securities"] = daily_coverage["trade_date"].map(values).fillna(0).astype(int)
    daily_coverage.to_csv(output / "daily_coverage.csv", index=False)
    calendar.to_parquet(output / "calendar.parquet", index=False)
    references = reference_exports(history, incoming, output, end)
    if frozen_overlap:
        comparisons = [normalized(pq.ParquetFile(market[day]).read(), "baostock_market") for day in overlap_days]
        audited = overlap_audit(pa.concat_tables(frozen_overlap), pa.concat_tables(comparisons))
        audited.to_parquet(output / "daily_overlap_audit.parquet", compression="zstd", index=False)
    info = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(), "start_date": min(coverage), "end_date": max(coverage),
        "historical_cutoff": CUTOFF, "sessions": len(coverage), "rows": sum(counts.values()),
        "instruments": len(distinct), "markets": dict(Counter(code[:2] for code in distinct)),
        "market_refresh_sessions": len(expected), "bse_source_partitions": len(northern), "rows_by_source": dict(source_counts),
        "daily_field_null_counts": dict(nulls), "daily_partitions": files, "references": references,
    }
    (output / "daily_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Daily export through {end}: {info['rows']:,} rows, {info['instruments']:,} securities", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--history-lake", type=Path, default=ROOT / "data" / "lake")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "a_share_full")
    args = parser.parse_args()
    build(Lake(args.history_lake), Lake(args.output / "source_lake"), args.output, args.end.isoformat())


if __name__ == "__main__":
    main()
