"""Extend the exact execution-window endpoint labels to a twenty-session holding horizon."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from stage_close1d_research_replay import load_json

POINTS = ROOT / "data/processed/a_share_execution_window_labels_v8"
DAILY = ROOT / "data/processed/a_share_daily_20100104_20261125_v1"
OUTPUT = ROOT / "data/processed/a_share_long_execution_labels_v8"


def run():
    if (OUTPUT / "manifest.json").exists():
        return
    parent = load_json(POINTS / "manifest.json")
    assert (
        not parent["holdout_accessed"]
        and parent["research_end_exclusive"] == "2025-01-01"
    )
    pa.set_cpu_count(8)
    paths = [str(POINTS / chunk["path"]) for chunk in parent["chunks"]]
    points = ds.dataset(paths, format="parquet").to_table().to_pandas()
    assert not points.duplicated(["security_id", "trade_date"]).any()
    lookup = points.set_index(["security_id", "trade_date"])
    calendar_path = ROOT / "data/a_share_full/calendar.parquet"
    calendar = pd.read_parquet(calendar_path, columns=["cal_date", "is_open"])
    days = pd.DatetimeIndex(
        pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq("1"), "cal_date"])
        .sort_values()
        .unique()
    )
    original = load_json(DAILY / "manifest.json")
    assert sha256_file(DAILY / "manifest.json") == parent["daily_manifest_sha256"]
    partitions = {}
    for year in range(2010, 2025):
        key = f"daily/year={year}/data.parquet"
        path = DAILY / key
        assert sha256_file(path) == original["partitions"][key]["sha256"]
        frame = pq.read_table(path, columns=["security_id", "trade_date"]).to_pandas()
        frame.trade_date = pd.to_datetime(frame.trade_date)
        index = days.get_indexer(frame.trade_date)
        assert (index >= 0).all() and (index + 22 < len(days)).all()
        frame["entry_date"] = days.take(index + 1)
        frame["exit20d_date"] = days.take(index + 21)
        frame["label20d_known_date"] = days.take(index + 22)
        a = lookup.reindex(
            pd.MultiIndex.from_arrays(
                [frame.security_id, frame.entry_date], names=lookup.index.names
            )
        )
        b = lookup.reindex(
            pd.MultiIndex.from_arrays(
                [frame.security_id, frame.exit20d_date], names=lookup.index.names
            )
        )
        p, q = a.execution_qfq_vwap.to_numpy(), b.execution_qfq_vwap.to_numpy()
        valid = (
            np.isfinite(p)
            & np.isfinite(q)
            & (p > 0)
            & (q > 0)
            & (
                a.qfq_segment_start_session.to_numpy()
                == b.qfq_segment_start_session.to_numpy()
            )
        )
        frame["vwap20d"] = np.divide(q, p, out=np.full(len(p), np.nan), where=valid) - 1
        rel = f"labels/year={year}/data.parquet"
        output = OUTPUT / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(output, index=False)
        partitions[str(year)] = {
            "path": rel,
            "sha256": sha256_file(output),
            "rows": len(frame),
            "valid": int(valid.sum()),
        }
        print(year, "long labels", valid.sum(), flush=True)
    receipt = {
        "protocol": "execution_window_vwap20d_v8",
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "window": ["14:50", "14:55"],
        "definition": "execution adjusted window VWAP at t+21 / t+1 minus one",
        "partitions": partitions,
        "endpoint_manifest_sha256": sha256_file(POINTS / "manifest.json"),
        "daily_manifest_sha256": parent["daily_manifest_sha256"],
        "calendar_sha256": sha256_file(calendar_path),
    }
    scratch = OUTPUT / "manifest.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n")
    scratch.replace(OUTPUT / "manifest.json")


if __name__ == "__main__":
    run()
