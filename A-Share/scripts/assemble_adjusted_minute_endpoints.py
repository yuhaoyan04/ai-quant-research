"""Publish the covered minute execution prices on a shared daily forward-adjustment scale."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from quant_research.daily_execution_labels import tail_prices
from quant_research.experiment_registry import sha256_file

from build_minute_qfq import BASE, DEFAULT, save_json, save_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minute", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baostock-tail", type=Path, default=BASE / "tail_baostock_recent_v1/tail_bars.parquet")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new endpoint output path")
    keys = ["instrument_id", "trade_date"]
    fields = [*keys, "preclose1455", "tail_vwap"]
    receipts = sorted(args.minute.glob("minute/source=*/**/manifest.json"))
    parts = [pd.read_parquet(path.parent / "endpoints.parquet", columns=fields) for path in receipts]
    if not parts:
        raise ValueError("No aligned minute partitions")
    prices = pd.concat(parts, ignore_index=True).dropna(subset=fields[2:], how="all")
    prices["trade_date"] = prices["trade_date"].astype("datetime64[ns]")
    if prices.duplicated(keys).any():
        raise ValueError("Overlapping minute source dates")
    if args.baostock_tail.exists():
        previous = tail_prices(args.baostock_tail)
        previous["trade_date"] = pd.to_datetime(previous["trade_date"]).astype("datetime64[ns]")
        daily = pd.read_parquet(args.minute / "daily/year=2026/data.parquet", columns=[*keys, "qfq_multiplier"])
        daily["trade_date"] = daily["trade_date"].astype("datetime64[ns]")
        previous = previous.merge(daily, on=keys, validate="one_to_one")
        previous["tail_vwap"] *= previous["qfq_multiplier"]
        prices = prices.set_index(keys).combine_first(previous.set_index(keys)[["tail_vwap"]]).reset_index()
    save_parquet(args.output, prices[fields])
    input_manifest = json.loads((args.minute / "daily_manifest.json").read_text())
    receipt = {"qfq_manifest_sha256": input_manifest["upstream_manifest_sha256"],
               "covered_stock_days": len(prices), "source_partitions": len(receipts),
               "non_null": {c: int(prices[c].notna().sum()) for c in fields[2:]}, "sha256": sha256_file(args.output)}
    save_json(args.output.with_suffix(".json"), receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
