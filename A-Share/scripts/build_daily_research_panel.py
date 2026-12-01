"""Publish raw daily factors and execution labels on the same point-in-time rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import pyarrow.compute as pc
import pyarrow.parquet as pq

from quant_research.daily_execution_labels import build as build_labels
from quant_research.daily_label_candidates import KEYS
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


PROCESSED = ROOT / "data/processed"
MINUTE = PROCESSED / "intraday_5m_qfq_code_changes_v1"
DAILY = PROCESSED / "daily_qfq_amount_verified_v1"
FACTORS = PROCESSED / "daily_factors_amount_verified_v1"
OUTPUT = PROCESSED / "daily_research_panel_v2"
TARGETS = {"preclose1455_1d": "close1d", "preclose1455_5d": "close5d",
           "tail_vwap1d": "vwap1d", "tail_vwap5d": "vwap5d", "close1d": "official_close1d", "close5d": "official_close5d"}


def build(stage: Path, daily: Path, factor: Path, minute: Path) -> dict:
    quotes = minute / "accepted_endpoints.parquet"
    endpoints = json.loads(quotes.with_suffix(".json").read_text())
    accepted = json.loads((minute / "acceptance.json").read_text())
    if endpoints["acceptance_snapshot_sha256"] != accepted["snapshot_sha256"]:
        raise ValueError("Minute quotes are from an earlier acceptance snapshot")
    daily_manifest = json.loads((daily / "manifest.json").read_text())
    factor_manifest = json.loads((factor / "manifest.json").read_text())
    intermediate = stage / "labels"
    auction = ROOT / "data/a_share_full/auction_sample_recent_v1/auction_prices.parquet"
    labels = build_labels(intermediate, daily, factor, None, auction, daily_fallbacks=True, minute_endpoints=quotes)
    partitions, total, active_total = {}, 0, 0
    factor_names = list(factor_manifest["non_null"])
    label_names = list(labels["non_null"])
    for relative, record in sorted(daily_manifest["partitions"].items()):
        checked_hash(daily / relative, record["sha256"])
        checked_hash(factor / relative, factor_manifest["partitions"][relative]["sha256"])
        checked_hash(intermediate / relative, labels["partitions"][relative]["sha256"])
        frame, x, y = (pq.ParquetFile(root / relative).read() for root in (daily, factor, intermediate))
        if not (frame.select(KEYS).equals(x.select(KEYS)) and frame.select(KEYS).equals(y.select(KEYS))):
            raise ValueError(f"Different daily price, factor or label keys: {relative}")
        flags = frame["canonical_security_day"]
        frame, x, y = (table.filter(flags) for table in (frame, x, y))
        for name in factor_names:
            frame = frame.append_column(name, x[name])
        for name in (*[key for key in y.column_names if key not in KEYS and key not in label_names], *label_names):
            frame = frame.append_column(TARGETS.get(name, name), y[name])
        count = pc.sum(frame["observed_trade"]).as_py() or 0
        total += len(frame)
        active_total += count
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(frame, target, compression="zstd", row_group_size=65_536)
        partitions[relative] = {"rows": len(frame), "observed_trades": count, "sha256": sha256_file(target),
                                "non_null": {TARGETS.get(k, k): len(y) - y[k].null_count for k in label_names}}
        print(f"Daily research panel {relative}: {len(frame):,} rows", flush=True)
    if active_total != accepted["expected_stock_days"]:
        raise ValueError("Daily traded security-days differ from the minute acceptance reference")
    return {"state": "complete" if accepted["state"] == "passed" else "partial",
            "rows": total, "observed_trades": active_total,
            "start_date": daily_manifest["start_date"], "end_date": daily_manifest["end_date"],
            "upstream": {"daily": sha256_file(daily / "manifest.json"), "factors": sha256_file(factor / "manifest.json"),
                         "minute_acceptance": accepted["snapshot_sha256"], "minute_endpoints": endpoints["sha256"],
                         "calendar": labels["calendar_sha256"]},
            "factor_columns": factor_names, "target_columns": [TARGETS.get(k, k) for k in label_names],
            "settings": {"labels": labels["settings"], "source_to_output_labels": TARGETS,
                         "signal_key": ["security_id", "trade_date"]},
            "non_null": {TARGETS.get(k, k): sum(p["non_null"][TARGETS.get(k, k)] for p in partitions.values())
                         for k in label_names}, "partitions": partitions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--minute", type=Path, default=MINUTE)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--factors", type=Path, default=FACTORS)
    args = parser.parse_args()
    with exclusive_lock(args.output.parent / f".{args.output.name}.lock"):
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as temporary:
            stage = Path(temporary)
            manifest = build(stage, args.daily, args.factors, args.minute)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            args.output.mkdir()
            try:
                for relative in (*manifest["partitions"], "manifest.json"):
                    target = args.output / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    (stage / relative).replace(target)
            except BaseException:
                rmtree(args.output)
                raise


if __name__ == "__main__":
    main()
