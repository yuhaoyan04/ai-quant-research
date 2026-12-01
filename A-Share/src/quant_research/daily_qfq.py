"""Build and query point-in-time, proportionally forward-adjusted A-share OHLC."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from math import exp, isclose, log
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_research.daily_pit import VERSION as PIT_VERSION, checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


VERSION = "daily_qfq_v1"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / VERSION
PRICES = ("open", "high", "low", "close")
INPUT_COLUMNS = (
    "security_id", "session_id", "canonical_security_day", "observed_trade", "trade_status",
    "close", "pre_close", "return_reference_consistent", "return_1d",
)
OUTPUT_FIELDS = (
    ("qfq_segment_start_session", pa.int32()),
    ("qfq_log_scale", pa.float64()),
    ("qfq_history_multiplier", pa.float64()),
    ("qfq_return_1d", pa.float64()),
    ("qfq_status", pa.string()),
)


@dataclass
class SecurityState:
    session: int = -1
    trade_session: int = -1
    close: float | None = None
    segment: int = -1
    log_scale: float = 0.0
    reset_reason: str = "initial"


def adjust_partition(table: pa.Table, state: dict[str, SecurityState]) -> tuple[pa.Table, dict]:
    """Process canonical observations chronologically, carrying state across years."""
    rows = table.select(INPUT_COLUMNS).to_pandas().itertuples(index=False, name=None)
    segments, scales, multipliers, returns, statuses = [], [], [], [], []
    scaled_links = resumption_links = 0
    max_chain_error = max_vendor_error_pp = 0.0

    for security_id, session, canonical, traded, trading_status, close, refer, consistent, vendor_return in rows:
        multiplier = daily_return = segment = scale = None
        if not canonical:
            status = "noncanonical"
        else:
            previous = state.get(security_id)
            if previous is None:
                previous = state[security_id] = SecurityState()
            if session <= previous.session:
                raise ValueError(f"Canonical sessions are not strictly increasing: {security_id}, {session}")
            if previous.session >= 0 and session > previous.session + 1:
                previous.close = None
                previous.reset_reason = "session_gap"
            previous.session = session

            if not traded:
                status = "no_trade" if trading_status == 0 else "invalid_trade"
                if status == "invalid_trade":
                    previous.close = None
                    previous.reset_reason = "invalid_previous_trade"
            else:
                if previous.close is None:
                    status = previous.reset_reason
                elif pd.isna(consistent):
                    status = "missing_reference"
                elif not consistent:
                    status = "inconsistent_reference"
                else:
                    status = "linked"

                if status == "linked":
                    multiplier = refer / previous.close
                    daily_return = close / refer - 1
                    new_scale = previous.log_scale - log(multiplier)
                    chained = (close / previous.close) * exp(new_scale - previous.log_scale) - 1
                    error = abs(chained - daily_return)
                    if not isclose(chained, daily_return, rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError(f"Return changed after scaling: {security_id}, {session}")
                    max_chain_error = max(max_chain_error, error)
                    max_vendor_error_pp = max(max_vendor_error_pp, abs(daily_return - vendor_return) * 100)
                    scaled_links += int(multiplier != 1)
                    resumption_links += int(session > previous.trade_session + 1)
                    previous.log_scale = new_scale
                else:
                    previous.segment = session
                    previous.log_scale = 0.0
                segment, scale = previous.segment, previous.log_scale
                previous.close, previous.trade_session = close, session

        segments.append(segment)
        scales.append(scale)
        multipliers.append(multiplier)
        returns.append(daily_return)
        statuses.append(status)

    output = table
    for (name, dtype), values in zip(OUTPUT_FIELDS, (segments, scales, multipliers, returns, statuses), strict=True):
        output = output.append_column(name, pa.array(values, type=dtype))
    return output, {
        "status_counts": dict(Counter(statuses)),
        "scaled_links": scaled_links,
        "resumption_links": resumption_links,
        "max_chain_return_error": max_chain_error,
        "max_vendor_return_difference_pp": max_vendor_error_pp,
    }


def build(source: Path, stage: Path) -> dict:
    manifest_path = source / "manifest.json"
    input_sha = sha256_file(manifest_path)
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_manifest["version"] != PIT_VERSION or not source_manifest["partitions"]:
        raise ValueError(f"Expected a nonempty {PIT_VERSION} dataset: {source}")

    state: dict[str, SecurityState] = {}
    partitions = {}
    statuses: Counter = Counter()
    for relative, entry in sorted(source_manifest["partitions"].items()):
        path = source / relative
        year = path.parent.name.removeprefix("year=")
        if relative != f"daily/year={year}/data.parquet" or len(year) != 4 or not year.isdecimal():
            raise ValueError(f"Unexpected annual partition path: {relative}")
        checked_hash(path, entry["sha256"])
        input_table = pq.ParquetFile(path).read()
        if len(input_table) != entry["rows"]:
            raise ValueError(f"Unexpected partition row count: {relative}")
        output, audit = adjust_partition(input_table, state)
        out_path = stage / relative
        out_path.parent.mkdir(parents=True)
        pq.write_table(output, out_path, compression="zstd", row_group_size=65_536)
        partitions[relative] = {**audit, "rows": len(output), "sha256": sha256_file(out_path)}
        statuses.update(audit["status_counts"])
        print(f"{year}  {len(output):,} rows", flush=True)

    if sha256_file(manifest_path) != input_sha or sum(statuses.values()) != source_manifest["counts"]["rows"]:
        raise ValueError("Input manifest or daily row count changed")
    return {
        "version": VERSION,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_manifest_sha256": input_sha,
        "raw_manifest_sha256": source_manifest["input_manifest_sha256"],
        "start_date": source_manifest["start_date"],
        "end_date": source_manifest["end_date"],
        "rows": sum(statuses.values()),
        "status_counts": dict(statuses),
        "scaled_links": sum(part["scaled_links"] for part in partitions.values()),
        "resumption_links": sum(part["resumption_links"] for part in partitions.values()),
        "max_chain_return_error": max(part["max_chain_return_error"] for part in partitions.values()),
        "max_vendor_return_difference_pp": max(part["max_vendor_return_difference_pp"] for part in partitions.values()),
        "settings": {
            "history_multiplier": "current session pre_close divided by previous observed raw close",
            "return_basis": "raw close divided by same-session pre_close minus one",
            "log_scale": "negative cumulative log of history multipliers within a connected segment",
            "price_at_anchor": "raw historical OHLC times exp(row log scale minus anchor log scale)",
            "availability": "available_date <= decision_date; anchor is the latest available observed trade",
            "breaks": "missing sessions, invalid active bars, or unavailable or inconsistent references",
            "suspension": "skip confirmed no-trade records inside otherwise continuous history",
        },
        "output_fields": {name: str(dtype) for name, dtype in OUTPUT_FIELDS},
        "partitions": partitions,
    }


def rolling_window(
    security_id: str, decision_date: date, lookback: int = 20, *, root: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    """Return up to lookback observed bars on the latest available segment and anchor."""
    if lookback < 1:
        raise ValueError("lookback must be positive")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != VERSION:
        raise ValueError(f"Expected {VERSION}: {root}")

    columns = ["instrument_id", "security_id", "trade_date", "available_date", *PRICES,
               "qfq_segment_start_session", "qfq_log_scale", "qfq_return_1d"]
    anchor = None
    parts = []
    remaining = lookback
    for relative in sorted(manifest["partitions"], reverse=True):
        year = int(Path(relative).parent.name.removeprefix("year="))
        if year > decision_date.year:
            continue
        filtered = pq.read_table(root / relative, columns=columns, filters=[
            ("security_id", "=", security_id), ("available_date", "<=", decision_date),
            ("observed_trade", "=", True), ("canonical_security_day", "=", True),
        ]).to_pandas().sort_values("trade_date")
        if filtered.empty:
            continue
        if anchor is None:
            anchor = filtered.iloc[-1]
        segment = filtered.loc[filtered["qfq_segment_start_session"] == anchor["qfq_segment_start_session"]]
        parts.append(segment.tail(remaining))
        remaining -= len(parts[-1])
        if remaining == 0 or len(segment) != len(filtered):
            break

    result = pd.concat(parts[::-1], ignore_index=True) if parts else pd.DataFrame(columns=columns)
    if anchor is None:
        result["qfq_anchor_date"] = pd.Series(dtype="object")
        for price in PRICES:
            result[f"qfq_{price}"] = pd.Series(dtype="float64")
    else:
        result["qfq_anchor_date"] = anchor["trade_date"]
        factor = np.exp(result["qfq_log_scale"] - anchor["qfq_log_scale"])
        for price in PRICES:
            result[f"qfq_{price}"] = result[price] * factor
    return result.drop(columns="qfq_log_scale")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_OUTPUT.parent / PIT_VERSION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("Source and output must be separate directories")
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}. Choose a new output directory.")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary)
            manifest = build(source, stage)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            output.mkdir()
            try:
                for relative in manifest["partitions"]:
                    destination = output / relative
                    destination.parent.mkdir(parents=True)
                    (stage / relative).replace(destination)
                (stage / "manifest.json").replace(output / "manifest.json")
            except BaseException:
                rmtree(output)
                raise
    print(f"{manifest['rows']:,} rows saved to {output}")


if __name__ == "__main__":
    main()
