from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_execution_window_labels as build
from quant_research.experiment_registry import sha256_file


def test_morning_extract_cannot_use_the_afternoon_quote_or_volume(
    tmp_path, monkeypatch
):
    day = pd.Timestamp("2023-08-25")
    rows = []
    for clock, price, shares in [
        ("09:35", 10.0, 500),
        ("09:45", 10.1, 1000),
        ("14:55", 999.0, 1000000),
    ]:
        rows.append(
            {
                "instrument_id": "sh.600000",
                "security_id": "sh.600000",
                "trade_date": day,
                "timestamp": pd.Timestamp(f"2023-08-25 {clock}"),
                "qfq_segment_start_session": pd.Timestamp("2006-01-04"),
                "qfq_multiplier": 0.5,
                "amount": price * shares,
                "shares": shares,
                "low": price - 0.01,
                "high": price + 0.01,
                "close": price,
                "quote_valid": True,
                "trades_valid": True,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_parquet(tmp_path / "raw.parquet", index=False)
    monkeypatch.setattr(build, "MINUTES", tmp_path)
    monkeypatch.setattr(build, "OUTPUT", tmp_path / "derived")
    monkeypatch.setattr(build, "MORNING", True)
    monkeypatch.setattr(
        build,
        "MANIFEST",
        {
            "bar_partitions": {
                "0": {
                    "path": "raw.parquet",
                    "sha256": sha256_file(tmp_path / "raw.parquet"),
                }
            }
        },
    )
    monkeypatch.setattr(
        build,
        "INDEX",
        {0: pd.DataFrame({"instrument_id": ["sh.600000"], "trade_date": [day]})},
    )
    result = build.extract(0)
    point = pd.read_parquet(tmp_path / "derived" / result["path"]).iloc[0]
    assert point.decision_quote == 10 and point.shares == 1000 and point.amount == 10100
    assert point.execution_qfq_vwap == pytest.approx(5.05)
    assert point.decision_time == "09:35:00" and not point.prefix_zero


def test_pretrade_extract_has_no_future_bars_or_holdout_rows(tmp_path, monkeypatch):
    rows = []
    for day, clock, price in [
        ("2023-01-03", "09:35", 10.0),
        ("2023-01-03", "09:45", 99.0),
        ("2025-01-03", "09:35", 999.0),
    ]:
        rows.append(
            {
                "instrument_id": "sh.600000",
                "security_id": "sh.600000",
                "trade_date": pd.Timestamp(day),
                "timestamp": pd.Timestamp(f"{day} {clock}"),
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "shares": 100.0,
                "amount": price * 100,
                "quote_valid": True,
                "trades_valid": True,
            }
        )
    pd.DataFrame(rows).to_parquet(tmp_path / "raw.parquet", index=False)
    monkeypatch.setattr(build, "MINUTES", tmp_path)
    monkeypatch.setattr(build, "OUTPUT", tmp_path / "derived")
    monkeypatch.setattr(build, "MORNING", False)
    monkeypatch.setattr(build, "PRETRADE", True)
    monkeypatch.setattr(
        build,
        "MANIFEST",
        {
            "bar_partitions": {
                "0": {
                    "path": "raw.parquet",
                    "sha256": sha256_file(tmp_path / "raw.parquet"),
                }
            }
        },
    )
    monkeypatch.setattr(
        build,
        "INDEX",
        {
            0: pd.DataFrame(
                {
                    "instrument_id": ["sh.600000"] * 2,
                    "trade_date": pd.to_datetime(["2023-01-03", "2025-01-03"]),
                }
            )
        },
    )
    result = build.extract(0)
    points = pd.read_parquet(tmp_path / "derived" / result["path"])
    assert (
        len(points) == 1 and points.close.iloc[0] == 10 and points.shares.iloc[0] == 100
    )
    assert "execution_qfq_vwap" not in points and "qfq_multiplier" not in points


@pytest.mark.parametrize("rich", [False, True])
def test_afternoon_prefix_excludes_later_bars_and_heldout_prices(
    tmp_path, monkeypatch, rich
):
    rows = []
    for day, clock, price in [
        ("2023-01-03", "09:35", 10.0),
        ("2023-01-03", "14:45", 12.0),
        ("2023-01-03", "14:55", 999.0),
        ("2025-01-03", "14:45", 9999.0),
    ]:
        rows.append(
            {
                "instrument_id": "sh.600000",
                "security_id": "sh.600000",
                "trade_date": pd.Timestamp(day),
                "timestamp": pd.Timestamp(f"{day} {clock}"),
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "shares": 100.0,
                "amount": price * 100,
                "quote_valid": True,
                "trades_valid": True,
            }
        )
    pd.DataFrame(rows).to_parquet(tmp_path / "raw.parquet", index=False)
    monkeypatch.setattr(build, "MINUTES", tmp_path)
    monkeypatch.setattr(build, "OUTPUT", tmp_path / "derived")
    monkeypatch.setattr(build, "MORNING", False)
    monkeypatch.setattr(build, "PRETRADE", True)
    monkeypatch.setattr(build, "AFTERNOON", True)
    monkeypatch.setattr(build, "RICH", rich)
    monkeypatch.setattr(
        build,
        "MANIFEST",
        {
            "bar_partitions": {
                "0": {
                    "path": "raw.parquet",
                    "sha256": sha256_file(tmp_path / "raw.parquet"),
                }
            }
        },
    )
    monkeypatch.setattr(
        build,
        "INDEX",
        {
            0: pd.DataFrame(
                {
                    "instrument_id": ["sh.600000"] * 2,
                    "trade_date": pd.to_datetime(["2023-01-03", "2025-01-03"]),
                }
            )
        },
    )
    result = build.extract(0)
    points = pd.read_parquet(tmp_path / "derived" / result["path"])
    assert len(points) == 1
    row = points.iloc[0]
    assert row.open == 10 and row.close == 12 and row.high == 12 and row.low == 10
    assert row.shares == 200 and row.amount == 2200 and row.observed_bars == 2
    assert row.last_observed_at == pd.Timestamp("2023-01-03 14:45")

    if rich:
        import numpy as np

        assert row.path_realized_vol == pytest.approx(np.log(1.2))
        assert row.path_signed_amount_share == pytest.approx(1200 / 2200)
        assert row.path_efficiency == pytest.approx(1)
        assert row.path_trade_coverage == pytest.approx(2 / 45)
