"""Publish a byte-verified snapshot of the A-share research tables."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from audit_intraday_5m import pin_sealed_file
from build_minute_qfq import save_json
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


PROCESSED = ROOT / "data/processed"
MINUTE = PROCESSED / "intraday_5m_qfq_code_changes_v1"
DAILY = PROCESSED / "daily_research_panel_v2"
OUTPUT = PROCESSED / "a_share_research_20060104_20261125_v1"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pin_file(source: Path, destination: Path, digest: str) -> None:
    if destination.is_symlink():
        raise ValueError(f"Frozen files must be local files: {destination}")
    if destination.is_file():
        if sha256_file(destination) != digest:
            raise ValueError(f"Existing frozen file differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    temporary.unlink(missing_ok=True)
    try:
        pin_sealed_file(source, temporary, digest)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def pin_bars(minute: Path, output: Path, endpoints: dict, workers: int) -> dict:
    partitions = {}
    sources = {}
    for number, item in endpoints["bar_partitions"].items():
        digest = item["sha256"]
        relative = f"bars/{digest[:2]}/{digest}.parquet"
        partitions[number] = {"path": relative, "sha256": digest}
        sources.setdefault(digest, (minute / item["path"], output / relative, digest))

    def pin(args: tuple[Path, Path, str]) -> None:
        pin_file(*args)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(pin, sources.values()), 1):
            if count % 2000 == 0 or count == len(sources):
                print(f"Five-minute files verified: {count:,}/{len(sources):,}", flush=True)
    return partitions


def freeze(minute: Path, daily: Path, output: Path, workers: int, *, prepare_bars: bool = False) -> dict | None:
    endpoints = read_json(minute / "accepted_endpoints.json")
    intraday = output / "five_minute"
    if prepare_bars:
        pin_bars(minute, intraday, endpoints, workers)
        return None

    accepted_path = minute / "acceptance.json"
    panel_path = daily / "manifest.json"
    accepted, panel = read_json(accepted_path), read_json(panel_path)
    snapshot = accepted["snapshot_sha256"]
    quotes = minute / "accepted_endpoints.parquet"
    if (accepted["shard_errors"] or accepted["unexpected_stock_days"]
            or endpoints["acceptance_snapshot_sha256"] != snapshot
            or panel["upstream"]["minute_acceptance"] != snapshot
            or panel["upstream"]["minute_endpoints"] != endpoints["sha256"]
            or panel["observed_trades"] != accepted["expected_stock_days"]
            or endpoints["accepted_stock_days"] != accepted["accepted_stock_days"]
            or pq.ParquetFile(quotes).metadata.num_rows != accepted["accepted_stock_days"]):
        raise ValueError("The daily panel, five-minute index and audit must use the same checked snapshot")

    partitions = pin_bars(minute, intraday, endpoints, workers)
    pin_file(quotes, intraday / "security_days.parquet", endpoints["sha256"])
    for name, field in (("acceptance_backlog.parquet", "backlog_sha256"),
                        ("accepted_daily_total_differences.parquet", "accepted_daily_total_differences_sha256"),
                        ("accepted_replacements.parquet", "accepted_replacements_sha256")):
        pin_file(minute / name, intraday / name, accepted[field])
    audit_digest = sha256_file(accepted_path)
    pin_file(accepted_path, intraday / "acceptance.json", audit_digest)
    save_json(intraday / "manifest.json", {**endpoints, "bar_partitions": partitions, "security_days": "security_days.parquet",
                                           "bar_selection": ["bar_partition", "instrument_id", "trade_date"]})

    daily_root = output / "daily_panel"
    for relative, item in panel["partitions"].items():
        pin_file(daily / relative, daily_root / relative, item["sha256"])
    panel_digest = sha256_file(panel_path)
    pin_file(panel_path, daily_root / "manifest.json", panel_digest)

    manifest = {
        "state": "frozen",
        "coverage_state": "complete" if accepted["state"] == "passed" else "partial",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_date": panel["start_date"],
        "end_date": panel["end_date"],
        "acceptance_snapshot_sha256": snapshot,
        "daily_panel": {"path": "daily_panel/manifest.json", "sha256": panel_digest,
                        "rows": panel["rows"], "factor_count": len(panel["factor_columns"])},
        "five_minute": {"path": "five_minute/manifest.json", "sha256": sha256_file(intraday / "manifest.json"),
                        "acceptance_sha256": audit_digest, "expected_stock_days": accepted["expected_stock_days"],
                        "accepted_stock_days": accepted["accepted_stock_days"],
                        "full_grid_stock_days": endpoints["full_grid_stock_days"],
                        "missing_stock_days": accepted["missing_stock_days"], "invalid_stock_days": accepted["invalid_stock_days"]},
        "targets": {name: panel["non_null"][name] for name in ("close1d", "close5d", "vwap1d", "vwap5d")},
    }
    save_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minute", type=Path, default=MINUTE)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--prepare-bars", action="store_true", help="verify and pin the content-addressed five-minute files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output / ".build.lock"):
        if (args.output / "manifest.json").exists():
            parser.error(f"Snapshot already frozen: {args.output}")
        result = freeze(args.minute, args.daily, args.output, args.workers, prepare_bars=args.prepare_bars)
    if result is not None:
        print(result, flush=True)


if __name__ == "__main__":
    main()
