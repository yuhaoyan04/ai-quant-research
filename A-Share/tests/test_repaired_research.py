from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from quant_research.research_boundary import (
    assert_research_dates,
    assert_research_manifest,
    evaluate_holdout,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_repaired_research import patch


def test_research_boundary_rejects_future_rows_and_manifests():
    assert_research_dates(["2024-12-31"])
    for value in ["2025-01-01", "2026-11-25"]:
        with pytest.raises(ValueError):
            assert_research_dates([value])
    assert_research_dates(["2024-12-31", None], allow_missing=True)
    for key in ["2025", "daily/year=2026/data.parquet"]:
        with pytest.raises(ValueError):
            assert_research_manifest({"partitions": {key: {}}})
    assert_research_manifest({"partitions": {"daily/year=2024/data.parquet": {}}})
    with pytest.raises(PermissionError):
        evaluate_holdout()


def test_repair_propagation_joins_stable_keys_and_does_not_touch_other_stocks():
    table = pa.Table.from_pydict(
        {
            "security_id": ["other", "sz.000018", "sz.000018"],
            "trade_date": pd.to_datetime(["2013-06-21", "2013-06-21", "2013-06-24"]),
            "close": [7.0, 9.92, 9.53],
        }
    )
    replacement = pd.DataFrame(
        {
            "security_id": ["sz.000018"],
            "trade_date": pd.to_datetime(["2013-06-21"]),
            "close": [10.03],
        }
    )
    result = patch(table, replacement, ["close"])
    assert result["close"].to_pylist() == [7.0, 10.03, 9.53]
    assert result.select(["security_id", "trade_date"]).equals(
        table.select(["security_id", "trade_date"])
    )
    with pytest.raises(ValueError):
        patch(table, pd.concat([replacement, replacement]), ["close"])


def test_minute_reader_rejects_holdout_before_any_file_read(monkeypatch):
    from quant_research.repaired_data import read_five_minute

    def forbidden(*args, **kwargs):
        raise AssertionError("Must reject the request before opening a data file")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    with pytest.raises(ValueError, match="sealed"):
        read_five_minute("sz.000018", "2024-12-31", "2025-01-02")
