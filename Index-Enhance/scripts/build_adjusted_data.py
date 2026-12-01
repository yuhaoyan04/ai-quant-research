"""Materialize constituent QFQ prices and official total-return benchmark series."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from shutil import rmtree

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT / "data" / "baseline"
SNAPSHOT = PROJECT / "data" / "snapshots" / "20261126T041806765481Z"
DAILY_SOURCE = PROJECT.parent / "A-Share" / "data" / "processed" / "daily_qfq_rebuilt_v1"
INDICES = {
    "000852": ("H00852", 1000),
    "000300": ("H00300", 300),
    "000688": ("000688CNY01", 50),
}
PRICES = ("open", "high", "low", "close")
DAILY_COLUMNS = [
    "instrument_id", "security_id", "trade_date", "available_date", "session_id",
    "source", "adjustflag", "quality_status", "canonical_security_day", "trade_status",
    "observed_trade", "volume", "amount", *PRICES, "pre_close", "qfq_status",
    "qfq_segment_start_session", "qfq_log_scale", "qfq_history_multiplier", "qfq_return_1d",
]
TOLERANCE = 1e-12


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_membership(snapshot: Path) -> pd.DataFrame:
    fields = {"index_code": str, "security_code": str}
    members = pd.read_csv(snapshot / "constituents.csv", dtype=fields)
    members = members.rename(columns={"as_of": "membership_as_of"})
    market = members["exchange"].map({"XSHG": "sh.", "XSHE": "sz."})
    members["instrument_id"] = market + members["security_code"]
    counts = {code: count for code, (_, count) in INDICES.items()}
    if (members["instrument_id"].isna().any()
            or members.duplicated(["index_code", "instrument_id"]).any()
            or members.groupby("index_code").size().to_dict() != counts
            or members["membership_as_of"].nunique() != 1):
        raise ValueError("Unexpected constituent snapshot")
    return members


def official_close(baseline: Path, code: str, full_return: bool) -> pd.Series:
    payload = json.loads((baseline / "source" / f"{code}.json").read_bytes())
    data = pd.DataFrame(payload["data"])
    series = pd.Series(data["close"].to_numpy(),
                       index=pd.to_datetime(data["tradeDate"], format="%Y%m%d"))
    if (payload["code"] != "200" or not data["indexCode"].eq(code).all()
            or not data["indexNameCnAll"].str.contains("全收益").eq(full_return).all()
            or not series.index.is_unique or not series.index.is_monotonic_increasing
            or not np.isfinite(series).all() or not series.gt(0).all()):
        raise ValueError(f"Invalid official index observations for {code}")
    return series


def build_indices(baseline: Path) -> tuple[pd.DataFrame, list[dict]]:
    previous = pd.read_csv(baseline / "index-total-return-daily.csv",
                           dtype={"index_code": str, "total_return_code": str},
                           parse_dates=["trade_date"])
    calendar = None
    results = []
    summaries = []
    for code, (return_code, _) in INDICES.items():
        data = previous.loc[previous["index_code"].eq(code)].sort_values("trade_date").copy()
        if data.empty or not data["total_return_code"].eq(return_code).all():
            raise ValueError(f"Missing or unexpected benchmark mapping for {code}")
        price = official_close(baseline, code, full_return=False)
        total = official_close(baseline, return_code, full_return=True)
        if calendar is None:
            calendar = price.index
        if (not price.index.equals(calendar) or not total.index.equals(calendar)
                or not pd.DatetimeIndex(data["trade_date"]).equals(calendar)
                or not np.array_equal(price, data["price_close"])
                or not np.array_equal(total, data["total_return_close"])):
            raise ValueError(f"Benchmark dates or levels differ from the official input for {code}")
        adjusted = total * (price.iloc[-1] / total.iloc[-1])
        if not np.allclose(adjusted.pct_change(), total.pct_change(), atol=TOLERANCE,
                           rtol=0, equal_nan=True):
            raise ValueError(f"Benchmark return changed during rebasing for {code}")
        if not np.isclose(adjusted.iloc[-1], price.iloc[-1], atol=TOLERANCE, rtol=0):
            raise ValueError(f"Benchmark ending levels do not match for {code}")
        data["total_return_forward_adjusted_close"] = adjusted.to_numpy()
        data["benchmark_daily_return"] = total.pct_change().to_numpy()
        results.append(data)
        raw_gain = float(price.iloc[-1] / price.iloc[0] - 1)
        total_gain = float(total.iloc[-1] / total.iloc[0] - 1)
        summaries.append({
            "index_code": code, "index_name": data["index_name"].iloc[0],
            "total_return_code": return_code, "sessions": len(data),
            "price_cumulative_return": raw_gain, "total_cumulative_return": total_gain,
            "difference_pp": 100 * (total_gain - raw_gain),
        })
    return pd.concat(results, ignore_index=True), summaries


def read_prices(source: Path, instruments: list[str], start: date, end: date) -> pd.DataFrame:
    parts = []
    for year in range(start.year, end.year + 1):
        path = source / "daily" / f"year={year}" / "data.parquet"
        table = pq.read_table(path, columns=DAILY_COLUMNS, filters=[
            ("instrument_id", "in", instruments),
            ("trade_date", ">=", start), ("trade_date", "<=", end),
        ])
        parts.append(table.to_pandas(split_blocks=True, date_as_object=False))
        print(f"{year}: read {len(table):,} constituent rows", flush=True)
    return pd.concat(parts, ignore_index=True)


def adjust_prices(bars: pd.DataFrame, instruments: list[str]) -> tuple[pd.DataFrame, dict]:
    if (bars.duplicated(["instrument_id", "trade_date"]).any()
            or not bars["adjustflag"].eq("3").all()
            or set(bars["instrument_id"]) != set(instruments)):
        raise ValueError("Incomplete or duplicated raw price panel")
    bars = bars.sort_values(["instrument_id", "trade_date"], ignore_index=True)
    traded = bars["observed_trade"] & bars["canonical_security_day"]
    observations = bars.loc[traded, [
        "security_id", "trade_date", "session_id", "qfq_segment_start_session",
        "qfq_log_scale", "close", "pre_close", "qfq_return_1d",
        "qfq_history_multiplier", "qfq_status",
    ]].copy()
    groups = observations.groupby(["security_id", "qfq_segment_start_session"], sort=False)
    if groups.ngroups == 0 or groups.size().sum() != len(observations):
        raise ValueError("Observed prices are missing chain identifiers")
    observations["qfq_anchor_date"] = groups["trade_date"].transform("last")
    observations["qfq_scale_to_anchor"] = np.exp(
        observations["qfq_log_scale"] - groups["qfq_log_scale"].transform("last")
    )
    output_columns = ["qfq_anchor_date", "qfq_scale_to_anchor"]
    for col in PRICES:
        name = f"qfq_{col}"
        observations[name] = bars.loc[traded, col] * observations["qfq_scale_to_anchor"]
        output_columns.append(name)

    prev = groups["close"].shift()
    elapsed = observations["session_id"] - groups["session_id"].shift()
    linked = prev.notna()
    if not observations.loc[linked, "qfq_status"].eq("linked").all():
        raise ValueError("Encountered a broken link within an adjustment segment")
    if not elapsed.loc[linked].gt(0).all():
        raise ValueError("Sessions are not increasing within a segment")
    raw_return = observations["close"] / prev - 1
    adjusted_return = observations["qfq_close"] / groups["qfq_close"].shift() - 1
    expected = observations["close"] / observations["pre_close"] - 1
    max_error = float((adjusted_return[linked] - expected[linked]).abs().max())
    if (not np.isfinite(max_error) or max_error > TOLERANCE
            or not np.allclose(adjusted_return[linked], observations.loc[linked, "qfq_return_1d"],
                               atol=TOLERANCE, rtol=0)
            or not np.allclose(observations.loc[linked, "qfq_history_multiplier"],
                               observations.loc[linked, "pre_close"] / prev[linked],
                               atol=TOLERANCE, rtol=0)):
        raise ValueError("Constituent QFQ returns do not match the original exchange references")
    numeric = observations[["qfq_scale_to_anchor", *(f"qfq_{col}" for col in PRICES)]]
    if not (np.isfinite(numeric) & numeric.gt(0)).all().all():
        raise ValueError("Nonpositive or invalid adjusted prices")
    anchors = observations["trade_date"].eq(observations["qfq_anchor_date"])
    if not np.array_equal(observations.loc[anchors, "qfq_close"], observations.loc[anchors, "close"]):
        raise ValueError("Adjusted closing price differs from raw closing price at the anchor")

    observations["sessions_since_previous_trade"] = elapsed.astype("Int32")
    observations["raw_return_since_previous_trade"] = raw_return
    observations["qfq_return_since_previous_trade"] = adjusted_return
    observations["qfq_daily_return"] = adjusted_return.where(elapsed.eq(1))
    output_columns += ["sessions_since_previous_trade", "raw_return_since_previous_trade",
                       "qfq_return_since_previous_trade", "qfq_daily_return"]
    bars = bars.drop(columns=["adjustflag", "canonical_security_day", "qfq_return_1d"])
    bars = bars.join(observations[output_columns])
    non_unit = observations["qfq_history_multiplier"].sub(1).abs().gt(TOLERANCE)
    summary = {
        "security_count": len(instruments), "rows": len(bars), "observed_rows": int(traded.sum()),
        "same_segment_return_checks": int(linked.sum()), "max_return_error": max_error,
        "non_unit_reference_links": int((linked & non_unit).sum()),
        "resumption_links": int(elapsed.gt(1).sum()), "segments": groups.ngroups,
        "status_counts": {key: int(value) for key, value in bars["qfq_status"].value_counts().items()},
    }
    return bars, summary


def write_dataset(source: Path, snapshot: Path, baseline: Path, destination: Path) -> None:
    members = read_membership(snapshot)
    instruments = sorted(members["instrument_id"].unique())
    indices, index_summary = build_indices(baseline)
    start, end = (indices["trade_date"].min().date(), indices["trade_date"].max().date())
    if members["membership_as_of"].iloc[0] != end.isoformat():
        raise ValueError("The constituent snapshot must agree with the benchmark end date")
    source_metadata = json.loads((source / "manifest.json").read_bytes())
    if source_metadata["version"] != "daily_qfq_v1":
        raise ValueError("Expected the verified A-Share proportional-adjustment panel")
    bars, summary = adjust_prices(read_prices(source, instruments, start, end), instruments)
    valid = bars.loc[bars["qfq_close"].notna()]
    coverage = valid.groupby("instrument_id")["trade_date"].agg(
        first_trade="min", last_trade="max", observed_rows="size"
    )
    if set(coverage.index) != set(instruments):
        raise ValueError("A constituent is missing valid adjusted prices")
    coverage["ends_on_anchor_session"] = coverage["last_trade"].eq(pd.Timestamp(end))
    coverage = members[["index_code", "index_name_zh", "instrument_id"]].merge(
        coverage, on="instrument_id", validate="many_to_one"
    )
    summary["ends_on_anchor_session"] = int(
        coverage.loc[coverage["ends_on_anchor_session"], "instrument_id"].nunique()
    )
    summary["coverage_by_index"] = [
        {"index_code": code, "securities": len(group),
         "observed_rows": int(group["observed_rows"].sum()),
         "starts_on_first_session": int(group["first_trade"].eq(pd.Timestamp(start)).sum()),
         "ends_on_anchor_session": int(group["ends_on_anchor_session"].sum())}
        for code, group in coverage.groupby("index_code")
    ]

    destination.mkdir(parents=True)
    try:
        members.to_csv(destination / "membership.csv", index=False)
        coverage.to_csv(destination / "coverage.csv", index=False, date_format="%Y-%m-%d")
        indices.to_csv(destination / "index_daily.csv", index=False, date_format="%Y-%m-%d")
        dates = {"trade_date", "available_date", "qfq_anchor_date"}
        table = pa.Table.from_pandas(bars, preserve_index=False)
        table = table.cast(pa.schema([
            (field.name, pa.date32() if field.name in dates else field.type)
            for field in table.schema
        ]))
        pq.write_table(table, destination / "constituent_prices.parquet",
                       compression="zstd", row_group_size=65536)
        if pq.ParquetFile(destination / "constituent_prices.parquet").metadata.num_rows != len(bars):
            raise ValueError("Written constituent row count differs from the verified input")
        metadata = {
            "schema_version": 1, "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "membership_scope": "constituents in the ending snapshot only",
            "constituents": summary, "benchmarks": index_summary,
            "inputs": {
                str(path.relative_to(PROJECT.parent)): file_hash(path)
                for path in (source / "manifest.json", snapshot / "constituents.csv",
                             baseline / "index-total-return-daily.csv",
                             *(baseline / "source" / f"{code}.json"
                               for price, (total, _) in INDICES.items() for code in (price, total)))
                if path.is_relative_to(PROJECT.parent)
            },
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": file_hash(p)}
                      for p in sorted(destination.iterdir())},
        }
        (destination / "manifest.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except BaseException:
        rmtree(destination)
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved {len(bars):,} constituent rows and {len(indices):,} benchmark rows to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-source", type=Path, default=DAILY_SOURCE)
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "final" / "20261125")
    args = parser.parse_args()
    write_dataset(args.daily_source.resolve(), SNAPSHOT, BASELINE, args.output.resolve())


if __name__ == "__main__":
    main()
