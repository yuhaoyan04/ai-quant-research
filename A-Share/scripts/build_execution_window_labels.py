"""Build research-only labels using precisely the replay's 14:50-14:55 VWAP."""

from concurrent.futures import ProcessPoolExecutor
import argparse
from datetime import date
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from stage_close1d_research_replay import load_json

MINUTES = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
DAILY = ROOT / "data/processed/a_share_daily_20100104_20261125_v1"
OUTPUT = ROOT / "data/processed/a_share_execution_window_labels_v8"
INDEX = None
MANIFEST = None
MORNING = False
PRETRADE = False
AFTERNOON = False
RICH = False


def extract(part):
    meta = MANIFEST["bar_partitions"][str(part)]
    path = MINUTES / meta["path"]
    dest = OUTPUT / "chunks" / f"{part}.parquet"
    receipt = dest.with_suffix(".json")
    if receipt.exists():
        old = load_json(receipt)
        if (
            old["source_sha256"] == meta["sha256"]
            and dest.exists()
            and sha256_file(dest) == old["sha256"]
        ):
            return old
    assert sha256_file(path) == meta["sha256"]
    columns = [
        "instrument_id",
        "security_id",
        "trade_date",
        "qfq_segment_start_session",
        "qfq_multiplier",
        "amount",
        "shares",
        "low",
        "high",
        "quote_valid",
        "trades_valid",
    ]
    if PRETRADE:
        columns = [
            "instrument_id",
            "security_id",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "shares",
            "amount",
            "quote_valid",
            "trades_valid",
        ]
    if AFTERNOON:
        columns.append("timestamp")
    if MORNING:
        columns.extend(["timestamp", "close"])
    window = (
        (pc.hour(ds.field("timestamp")) == 9)
        & pc.minute(ds.field("timestamp")).isin([35, 45])
        if MORNING
        else (pc.hour(ds.field("timestamp")) == 14)
        & (pc.minute(ds.field("timestamp")) == 55)
    )
    if PRETRADE:
        window = (pc.hour(ds.field("timestamp")) == 9) & (
            pc.minute(ds.field("timestamp")) == 35
        )
    if AFTERNOON:
        hour = pc.hour(ds.field("timestamp"))
        minute = pc.minute(ds.field("timestamp"))
        window = (hour >= 9) & ((hour < 14) | ((hour == 14) & (minute <= 45)))
    condition = (
        (ds.field("trade_date") >= pd.Timestamp("2010-01-01"))
        & (ds.field("trade_date") < pd.Timestamp("2025-01-01"))
        & window
    )
    frame = pq.read_table(
        path, columns=columns, filters=condition, use_threads=False
    ).to_pandas()
    frame.trade_date = pd.to_datetime(frame.trade_date)
    allowed = INDEX[part]
    frame = frame.merge(
        allowed,
        on=["instrument_id", "trade_date"],
        how="inner",
        validate="many_to_one" if MORNING or AFTERNOON else "one_to_one",
    )
    if MORNING:
        keys = ["security_id", "instrument_id", "trade_date"]
        first = frame.loc[frame.timestamp.dt.minute.eq(35)].copy()
        first["decision_quote"] = first.close.where(first.quote_valid.eq(True))
        first["prefix_zero"] = (
            first.quote_valid.eq(True)
            & first.trades_valid.eq(True)
            & first.shares.eq(0)
        )
        frame = frame.loc[frame.timestamp.dt.minute.eq(45)].merge(
            first[[*keys, "decision_quote", "prefix_zero"]],
            on=keys,
            how="left",
            validate="one_to_one",
        )
        frame["decision_time"] = "09:35:00"
    if PRETRADE:
        if RICH:
            from intraday_path_features import path_fields

            path_stats = path_fields(frame)
            frame = prefix_fields(frame).merge(
                path_stats,
                on=["security_id", "instrument_id", "trade_date"],
                validate="one_to_one",
            )
        else:
            frame = prefix_fields(frame) if AFTERNOON else frame[columns]
    else:
        frame = execution_fields(frame)
    assert not frame.duplicated(["security_id", "trade_date"]).any()
    dest.parent.mkdir(parents=True, exist_ok=True)
    scratch = dest.with_suffix(".partial")
    frame.to_parquet(scratch, index=False)
    scratch.replace(dest)
    result = {
        "path": str(dest.relative_to(OUTPUT)),
        "source_sha256": meta["sha256"],
        "sha256": sha256_file(dest),
        "rows": len(frame),
    }
    receipt.write_text(json.dumps(result) + "\n")
    return result


def prefix_fields(frame):
    """Collapse only bars already completed by 14:45, retaining explicit validity."""
    frame = frame.sort_values("timestamp", kind="stable").copy()
    quote = frame.quote_valid.eq(True).fillna(False)
    for name in ["open", "high", "low", "close"]:
        quote &= np.isfinite(frame[name]) & frame[name].gt(0)
    quote &= frame.high.ge(frame[["open", "close"]].max(axis=1)) & frame.low.le(
        frame[["open", "close"]].min(axis=1)
    )
    valid = (
        quote
        & frame.trades_valid.eq(True).fillna(False)
        & np.isfinite(frame.shares)
        & frame.shares.ge(0)
        & np.isfinite(frame.amount)
        & frame.amount.ge(0)
    )
    frame.loc[~quote, ["open", "high", "low", "close"]] = np.nan
    frame.loc[~valid, ["shares", "amount"]] = np.nan
    frame["quote_valid"], frame["trades_valid"] = quote, valid
    grouped = frame.groupby(["security_id", "instrument_id", "trade_date"], sort=False)
    out = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        quote_valid=("quote_valid", "max"),
        trades_valid=("trades_valid", "max"),
        observed_bars=("timestamp", "size"),
        valid_trade_bars=("trades_valid", "sum"),
        last_observed_at=("timestamp", "max"),
    )
    out[["shares", "amount"]] = grouped[["shares", "amount"]].sum(min_count=1)
    return out.reset_index()


def execution_fields(frame):
    valid = frame.quote_valid.eq(True) & frame.trades_valid.eq(True).fillna(False)
    for name in ["amount", "shares", "low", "high"]:
        valid &= np.isfinite(frame[name]) & frame[name].ge(0)
    valid &= (
        frame.amount.gt(0)
        & frame.shares.gt(0)
        & np.isfinite(frame.qfq_multiplier)
        & frame.qfq_multiplier.gt(0)
    )
    frame["execution_qfq_vwap"] = (
        frame.amount / frame.shares * frame.qfq_multiplier
    ).where(valid)
    output_columns = [
        "security_id",
        "instrument_id",
        "trade_date",
        "qfq_segment_start_session",
        "execution_qfq_vwap",
    ]
    if MORNING:
        output_columns.extend(
            [
                "decision_quote",
                "decision_time",
                "prefix_zero",
                "low",
                "high",
                "shares",
                "amount",
                "quote_valid",
                "trades_valid",
            ]
        )
    frame = frame[output_columns]
    return frame


def run(workers=24):
    global INDEX, MANIFEST
    if (OUTPUT / "manifest.json").exists():
        return
    MANIFEST = load_json(MINUTES / "manifest.json")
    INDEX = pd.read_parquet(
        MINUTES / MANIFEST["security_days"],
        columns=["instrument_id", "trade_date", "bar_partition"],
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    INDEX.trade_date = pd.to_datetime(INDEX.trade_date)
    INDEX.bar_partition = INDEX.bar_partition.astype(int)
    assert not INDEX.duplicated(["instrument_id", "trade_date"]).any()
    jobs = INDEX.bar_partition.unique().tolist()
    # Partition the membership index once, avoiding a whole-index scan per file.
    groups = {
        part: group[["instrument_id", "trade_date"]]
        for part, group in INDEX.groupby("bar_partition", sort=False)
    }
    INDEX = groups
    print("Minute partitions", len(jobs), flush=True)
    receipts = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for i, result in enumerate(pool.map(extract, jobs, chunksize=8), 1):
            receipts.append(result)
            if i % 500 == 0:
                print("Extracted", i, "/", len(jobs), flush=True)
    if PRETRADE:
        receipt = {
            "rich_path_features": RICH,
            "protocol": (
                "pretrade_prefix_v16" if AFTERNOON else "pretrade_first_bar_v11"
            ),
            "holdout_accessed": False,
            "research_end_exclusive": "2025-01-01",
            "observation_time": "14:45" if AFTERNOON else "09:35",
            "minute_manifest_sha256": sha256_file(MINUTES / "manifest.json"),
            "chunks": receipts,
        }
        scratch = OUTPUT / "manifest.partial"
        scratch.write_text(json.dumps(receipt, indent=2) + "\n")
        scratch.replace(OUTPUT / "manifest.json")
        return
    points = pd.concat(
        [pd.read_parquet(OUTPUT / r["path"]) for r in receipts], ignore_index=True
    )
    assert not points.duplicated(["security_id", "trade_date"]).any()
    lookup = points.set_index(["security_id", "trade_date"])
    original = load_json(DAILY / "manifest.json")
    partitions = {}
    for year in range(2010, 2025):
        name = f"daily/year={year}/data.parquet"
        source = DAILY / name
        assert sha256_file(source) == original["partitions"][name]["sha256"]
        fields = [
            "security_id",
            "trade_date",
            "entry_date",
            "exit5d_date",
            "label5d_known_date",
        ]
        frame = pq.read_table(source, columns=fields).to_pandas()
        for c in fields[1:]:
            frame[c] = pd.to_datetime(frame[c])
        entry = lookup.reindex(
            pd.MultiIndex.from_arrays(
                [frame.security_id, frame.entry_date], names=lookup.index.names
            )
        )
        exit = lookup.reindex(
            pd.MultiIndex.from_arrays(
                [frame.security_id, frame.exit5d_date], names=lookup.index.names
            )
        )
        a, b = entry.execution_qfq_vwap.to_numpy(), exit.execution_qfq_vwap.to_numpy()
        segment = (
            entry.qfq_segment_start_session.to_numpy()
            == exit.qfq_segment_start_session.to_numpy()
        )
        valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & segment
        frame["vwap5d"] = np.divide(b, a, out=np.full(len(a), np.nan), where=valid) - 1
        rel = f"labels/year={year}/data.parquet"
        dest = OUTPUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(dest, index=False)
        partitions[str(year)] = {
            "path": rel,
            "sha256": sha256_file(dest),
            "rows": len(frame),
            "valid": int(valid.sum()),
        }
        print(year, "valid", valid.sum(), flush=True)
    receipt = {
        "protocol": (
            "morning_window_vwap5d_v9" if MORNING else "execution_window_vwap5d_v8"
        ),
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "window": ["09:40", "09:45"] if MORNING else ["14:50", "14:55"],
        "definition": "adjusted window VWAP at t+6 / t+1 minus one",
        "partitions": partitions,
        "minute_manifest_sha256": sha256_file(MINUTES / "manifest.json"),
        "daily_manifest_sha256": sha256_file(DAILY / "manifest.json"),
        "chunks": receipts,
    }
    scratch = OUTPUT / "manifest.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n")
    scratch.replace(OUTPUT / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--morning", action="store_true")
    parser.add_argument("--pretrade", action="store_true")
    parser.add_argument("--afternoon", action="store_true")
    parser.add_argument("--rich", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    assert sum([args.pretrade, args.morning, args.afternoon, args.rich]) <= 1
    if args.morning:
        MORNING = True
        OUTPUT = ROOT / "data/processed/a_share_morning_execution_labels_v9"
    if args.pretrade:
        PRETRADE = True
        OUTPUT = ROOT / "data/processed/a_share_pretrade_0935_v11"
    if args.afternoon:
        PRETRADE = AFTERNOON = True
        OUTPUT = ROOT / "data/processed/a_share_pretrade_1445_v16"
    if args.rich:
        PRETRADE = AFTERNOON = RICH = True
        OUTPUT = ROOT / "data/processed/a_share_pretrade_path_1445_v18"
    run(args.workers)
