"""Fill missing factors with the same-day median, using zero if there are no finite donors."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build_minute_qfq import save_json
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


PROCESSED = ROOT / "data/processed"
SOURCE = PROCESSED / "a_share_daily_20100104_20261125_v1"
OUTPUT = PROCESSED / "a_share_daily_20100104_20261125_median_v2"


def column_quality(column: pa.ChunkedArray) -> dict[str, int]:
    quality = {"missing": column.null_count, "positive_infinity": 0, "negative_infinity": 0}
    if pa.types.is_floating(column.type):
        values = column.to_numpy()
        quality.update(missing=int(np.isnan(values).sum()), positive_infinity=int(np.isposinf(values).sum()),
                       negative_infinity=int(np.isneginf(values).sum()))
    return quality


def impute_factor(values: np.ndarray, day_codes: np.ndarray, days: pd.Index,
                  observed: np.ndarray) -> tuple[np.ndarray, dict]:
    missing = np.isnan(values)
    finite = np.isfinite(values)
    donors = pd.Series(values).where(finite)
    medians = donors.groupby(day_codes, sort=False).median().reindex(range(len(days))).to_numpy(copy=True)
    overflow = np.isinf(medians)
    if overflow.any():
        # Halving before averaging the middle values avoids overflow for large finite donors.
        affected = overflow[day_codes]
        scaled_medians = (donors[affected] / 2).groupby(day_codes[affected], sort=False).median()
        medians[overflow] = scaled_medians.reindex(np.flatnonzero(overflow)).to_numpy() * 2
    no_donors = np.isnan(medians)
    fill_values = np.where(no_donors, 0.0, medians)
    zero_fills = int((missing & no_donors[day_codes]).sum())
    filled = int(missing.sum())
    out = values.copy()
    out[missing] = fill_values[day_codes[missing]]
    still_missing = np.isnan(out)
    return out, {"finite_before": int(finite.sum()), "missing_before": filled,
                 "filled": filled, "filled_with_median": filled - zero_fills, "filled_with_zero": zero_fills,
                 "missing_after": int(still_missing.sum()),
                 "observed_missing_before": int((observed & missing).sum()),
                 "observed_missing_after": int((observed & still_missing).sum()),
                 "dates_without_finite_donors": [day.date().isoformat() for day in days[no_donors]]}


def prepare_partition(table: pa.Table, factors: list[str]) -> tuple[pa.Table, dict, dict]:
    dates = table["trade_date"].to_pandas(date_as_object=False)
    day_codes, days = pd.factorize(dates, sort=False)
    if (day_codes < 0).any() or not len(days):
        raise ValueError("Expected a nonempty partition with valid signal dates")
    observed = table["observed_trade"].to_numpy()
    audit = {field.name: column_quality(table[field.name]) for field in table.schema}
    out, fills = table, {}
    for name in factors:
        field = table.schema.field(name)
        if not pa.types.is_floating(field.type):
            raise ValueError(f"Expected a floating-point factor: {name}")
        values, fills[name] = impute_factor(table[name].to_numpy(), day_codes, days, observed)
        if fills[name]["filled"]:
            out = out.set_column(table.schema.get_field_index(name), field,
                                 pa.array(values, type=field.type, from_pandas=True))
    return out, audit, fills


def build(source: Path, output: Path, workers: int) -> dict:
    source_manifest = source / "manifest.json"
    source_digest = sha256_file(source_manifest)
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    factors = manifest["factor_columns"]
    if not factors or len(factors) != len(set(factors)) or set(factors) & set(manifest["target_columns"]):
        raise ValueError("Factor columns must be unique and separate from targets")

    def process(item: tuple[str, dict]) -> tuple[str, dict, dict, dict]:
        relative, receipt = item
        year = int(Path(relative).parent.name.removeprefix("year="))
        if relative != f"daily/year={year}/data.parquet":
            raise ValueError(f"Unexpected daily partition: {relative}")
        file = source / relative
        checked_hash(file, receipt["sha256"])
        table = pq.ParquetFile(file).read()
        dates = table["trade_date"].to_pandas(date_as_object=False)
        if len(table) != receipt["rows"] or not dates.dt.year.eq(year).all():
            raise ValueError(f"Invalid rows or dates in partition: {relative}")
        prepared, quality, fills = prepare_partition(table, factors)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".partial")
        try:
            pq.write_table(prepared, temp, compression="zstd", row_group_size=65_536)
            digest = sha256_file(temp)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        print(f"{year}: {len(table):,} rows, {sum(x['filled'] for x in fills.values()):,} factor cells filled", flush=True)
        return relative, {**receipt, "sha256": digest}, quality, fills

    partitions, input_quality = {}, {}
    total_fills = {name: Counter() for name in factors}
    no_donors = {name: [] for name in factors}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for relative, receipt, quality, fills in pool.map(process, sorted(manifest["partitions"].items())):
            partitions[relative] = receipt
            for column, stats in quality.items():
                input_quality.setdefault(column, Counter()).update(stats)
            for column, result in fills.items():
                no_donors[column].extend(result.pop("dates_without_finite_donors"))
                total_fills[column].update(result)
    if sha256_file(source_manifest) != source_digest or sum(p["rows"] for p in partitions.values()) != manifest["rows"]:
        raise ValueError("Source manifest or row count changed")
    manifest.pop("frozen_at_utc", None)
    return {**manifest, "state": "prepared", "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "preprocessing_source_panel": {"path": str(source), "manifest_sha256": source_digest},
            "partitions": partitions,
            "factor_imputation": {
                "method": "median of finite values on the same trade_date",
                "recipient_rows": "all rows, preserving their observed_trade flag",
                "infinities": "preserve signed values; exclude from median donors",
                "undetermined_medians": "fill missing cells with 0.0 when no finite same-day donors exist",
                "input_column_quality": input_quality,
                "factor_coverage": {name: {**stats, "dates_without_finite_donors": no_donors[name]}
                                    for name, stats in total_fills.items()},
            }}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.workers < 1 or source == output or source in output.parents or output in source.parents:
        parser.error("Use separate source and output directories and at least one worker")
    with exclusive_lock(output / ".build.lock"):
        if (output / "manifest.json").exists():
            parser.error(f"Output already published: {output}")
        save_json(output / "manifest.json", build(source, output, args.workers))


if __name__ == "__main__":
    main()
