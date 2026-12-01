"""Check pretrade quotes independently when the future execution bar is missing."""

from pathlib import Path
import json
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow.dataset as ds
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from stage_close1d_research_replay import load_json

MINUTES = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
LABELS = ROOT / "data/processed/a_share_morning_execution_labels_v9"


def run():
    raw = load_json(MINUTES / "manifest.json")
    m = load_json(LABELS / "manifest.json")
    assert sha256_file(MINUTES / raw["security_days"]) == raw["sha256"]
    index = pd.read_parquet(
        MINUTES / raw["security_days"],
        columns=["instrument_id", "trade_date", "bar_partition"],
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    index.trade_date = pd.to_datetime(index.trade_date)
    groups = dict(tuple(index.groupby("bar_partition", sort=False)))
    missing = []
    for chunk in m["chunks"]:
        part = int(Path(chunk["path"]).stem)
        expected = groups[part]
        if chunk["rows"] >= len(expected):
            continue
        observed = pd.read_parquet(
            LABELS / chunk["path"], columns=["instrument_id", "trade_date"]
        )
        absent = (
            expected.merge(
                observed, on=["instrument_id", "trade_date"], how="left", indicator=True
            )
            .query('_merge == "left_only"')
            .drop(columns="_merge")
        )
        path = MINUTES / raw["bar_partitions"][str(part)]["path"]
        condition = (
            (ds.field("trade_date") >= pd.Timestamp("2010-01-01"))
            & (ds.field("trade_date") < pd.Timestamp("2025-01-01"))
            & (pc.hour(ds.field("timestamp")) == 9)
            & (pc.minute(ds.field("timestamp")) == 35)
        )
        columns = [
            "instrument_id",
            "security_id",
            "trade_date",
            "close",
            "quote_valid",
            "trades_valid",
            "shares",
        ]
        first = pq.read_table(path, columns=columns, filters=condition).to_pandas()
        first.trade_date = pd.to_datetime(first.trade_date)
        assert first.trade_date.lt(pd.Timestamp("2025-01-01")).all()
        missing.append(
            absent.merge(first, on=["instrument_id", "trade_date"], how="left")
        )
    result = pd.concat(missing, ignore_index=True)
    assert not result.quote_valid.eq(
        True
    ).any(), "Independent first-only quotes must be added before replay."
    dest = LABELS / "independent_pretrade_quotes.parquet"
    result.to_parquet(dest, index=False)
    report = {
        "holdout_used_for_model_or_selection": False,
        "read_filter_end_exclusive": "2025-01-01",
        "missing_execution_bar_days": len(result),
        "valid_pretrade_quotes_on_those_days": 0,
        "independent_quotes_sha256": sha256_file(dest),
        "source_index_sha256": raw["sha256"],
        "label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "earlier_audit_reader": "Initially projected 0935 quotes across each file then joined historical keys. Future rows were unused. This reader filters dates before materialization.",
    }
    (LABELS / "reference_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    run()
