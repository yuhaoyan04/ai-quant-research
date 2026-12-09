"""Regression controls for the market-only retrospective audit."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_retrospective_price_panel import audited_year


@pytest.fixture
def cross_year_halt():
    source = pd.DataFrame({
        "instrument_id": ["sz.000001"],
        "security_id": ["sz.000001"],
        "trade_date": pd.to_datetime(["2025-01-02"]),
        "available_date": pd.to_datetime(["2025-01-03"]),
        "observed_trade": [False],
        "is_st": [0],
        "trade_status": [0],
        "open": [float("nan")],
        "high": [float("nan")],
        "low": [float("nan")],
        "close": [float("nan")],
        "pre_close": [float("nan")],
        "volume": [float("nan")],
        "amount": [float("nan")],
    })
    panel = source.assign(mark_close=10.0, execution_eligible=False,
                          modeled_volume_capacity=0.0, price_treatment="nontrading")
    return source, panel


def test_marks_carry_across_years_without_observed_trade(cross_year_halt):
    source, panel = cross_year_halt
    result = audited_year(panel, 2025, source, {"sz.000001": 10.0}, {"sz.000001"})
    assert result["valuation_mark_rows"] == 1
    assert result["execution_eligible_rows"] == 0


@pytest.mark.parametrize(("field", "value", "message"), [
    ("mark_close", 11.0, "Mark uses"),
    ("execution_eligible", True, "eligibility differs"),
    ("modeled_volume_capacity", 1.0, "Modeled capacity"),
    ("price_treatment", "observed", "invalid price provenance"),
])
def test_halt_tampering_rejected(cross_year_halt, field, value, message):
    source, panel = cross_year_halt
    panel[field] = value
    with pytest.raises(ValueError, match=message):
        audited_year(panel, 2025, source, {"sz.000001": 10.0}, {"sz.000001"})


def test_missing_session_rejected(cross_year_halt):
    source, panel = cross_year_halt
    with pytest.raises(ValueError, match="source coverage"):
        audited_year(panel.iloc[0:0], 2025, source, {}, set())
