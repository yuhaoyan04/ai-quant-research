import pytest
from quant_research.historical_identifiers import resolve_at


def test_action_uses_record_date_identity_not_a_global_current_code_guess():
    intervals = {
        "sh.601607": [
            ("sh.601607", "2006-01-04", "2009-12-31"),
            ("sh.600849", "2010-03-05", "2024-12-31"),
        ]
    }
    assert resolve_at(intervals, "sh.601607", "2008-08-25") == "sh.601607"
    assert resolve_at(intervals, "sh.601607", "2024-07-19") == "sh.600849"
    with pytest.raises(ValueError):
        resolve_at(intervals, "sh.601607", "2010-02-01")


def test_overlapping_or_unobserved_identity_is_not_silently_selected():
    with pytest.raises(ValueError):
        resolve_at({"x": [("a", "2020", "2024"), ("b", "2020", "2024")]}, "x", "2023")
    with pytest.raises(ValueError):
        resolve_at({}, "x", "2023")
