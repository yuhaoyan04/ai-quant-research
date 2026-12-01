"""Read the current repaired research archive; resolve minute replacements explicitly."""

from pathlib import Path
import json
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import assert_research_dates

CURRENT = ROOT / "config/current_research.yaml"


def read_five_minute(instrument_id, first, last, columns=None):
    import yaml

    assert_research_dates([first, last])
    if pd.Timestamp(first) > pd.Timestamp(last):
        raise ValueError("Invalid date interval")
    current = yaml.safe_load(CURRENT.read_text())
    minute = ROOT / current["five_minute"]
    m = json.loads((minute / "manifest.json").read_text())
    filters = [
        ("instrument_id", "=", instrument_id),
        ("trade_date", ">=", pd.Timestamp(first)),
        ("trade_date", "<=", pd.Timestamp(last)),
        ("trade_date", "<", pd.Timestamp("2025-01-01")),
    ]
    if instrument_id == m["security_id"]:
        rec = m["replacement_bars"]
        path = minute / rec["path"]
        assert sha256_file(path) == rec["sha256"]
        return pd.read_parquet(path, columns=columns, filters=filters)
    base = ROOT / m["base"]
    assert sha256_file(base / "manifest.json") == m["base_manifest_sha256"]
    parent = json.loads((base / "manifest.json").read_text())
    index = pd.read_parquet(
        base / parent["security_days"],
        columns=["instrument_id", "trade_date", "bar_partition"],
        filters=filters,
    )
    frames = []
    for part, chosen in index.groupby("bar_partition"):
        rec = parent["bar_partitions"][str(int(part))]
        path = base / rec["path"]
        assert sha256_file(path) == rec["sha256"]
        fields = (
            None
            if columns is None
            else list(dict.fromkeys(["instrument_id", "trade_date", *columns]))
        )
        frame = pd.read_parquet(path, columns=fields, filters=filters)
        frame.trade_date = pd.to_datetime(frame.trade_date)
        chosen = chosen.copy()
        chosen.trade_date = pd.to_datetime(chosen.trade_date)
        frames.append(
            frame.merge(
                chosen[["instrument_id", "trade_date"]],
                on=["instrument_id", "trade_date"],
                validate="many_to_one",
            )
        )
    if not frames:
        return pd.DataFrame(columns=columns)
    result = pd.concat(frames, ignore_index=True)
    return result if columns is None else result[columns]
