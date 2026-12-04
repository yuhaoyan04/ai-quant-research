import inspect
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adjustment_policy_v46 import adjustment_step
from research_preprocessing_v46 import y_transform
import numpy as np


def test_opening_price_cannot_enter_adjustment_policy():
    assert "open" not in inspect.signature(adjustment_step).parameters
    # Moutai 2020-02-03: opening985 vs previous1052.80 does not alter reference.
    decision = adjustment_step(1052.80, 1052.80, vendor_before=1, vendor_after=1)
    assert decision.multiplier == 1


def test_cash_dividend_and_split_are_documented_not_inferred_from_open():
    assert adjustment_step(
        1521.50, 1490.62, announced_reference=1521.50 - 30.876
    ).multiplier == pytest.approx(1490.62 / 1521.50)
    assert (
        adjustment_step(62.48, 51.82, announced_reference=(62.48 - 0.3) / 1.2).status
        == "announcement_verified"
    )


def test_delisting_loss_must_not_be_smoothed_as_a_corporate_action():
    assert (
        adjustment_step(4.56, 0.88, vendor_before=1, vendor_after=1).multiplier is None
    )
    assert adjustment_step(0.88, 0.88, vendor_before=1, vendor_after=1).multiplier == 1
    assert (
        adjustment_step(4.56, 0.88, previous_trade_unresolved=True).status
        == "unresolved_trade_status"
    )


def test_one_cent_difference_is_not_automatically_a_rounding_action():
    assert (
        adjustment_step(0.17, 0.16, vendor_before=1, vendor_after=1).multiplier is None
    )


def test_announcement_can_explain_incomplete_vendor_archive_but_not_wrong_reference():
    assert adjustment_step(10, 9, announced_reference=8).multiplier is None
    assert (
        adjustment_step(10, 9, vendor_before=9, vendor_after=10).status
        == "vendor_corroborated_not_independent"
    )


def test_y_transforms_are_signal_date_local_with_ties_and_constant_cross_section():
    d = np.array(["2019-01-02"] * 3 + ["2019-01-03"] * 2, dtype="datetime64[D]")
    y = np.array([-0.1, 0, 0.1, 0.4, 0.4])
    np.testing.assert_allclose(y_transform(y, d, "y_rank"), [-1, 0, 1, 0, 0])
    np.testing.assert_allclose(
        y_transform(y, d, "y_zscore"), [-np.sqrt(1.5), 0, np.sqrt(1.5), 0, 0]
    )
    np.testing.assert_allclose(y_transform(y, d, "reference"), [-0.1, 0, 0.1, 0, 0])
