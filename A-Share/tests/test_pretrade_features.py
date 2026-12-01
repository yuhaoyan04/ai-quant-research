from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pretrade_features import first_bar_features
from fit_annual_refresh import annual_mask


def test_pretrade_normalization_and_future_fields_cannot_change_features():
    raw = pd.DataFrame(
        {
            "open": [10.0, 20.0, 30.0],
            "close": [10.1, 19.9, 30.0],
            "high": [10.2, 20.2, 30.0],
            "low": [9.9, 19.8, 30.0],
            "shares": [100.0, 100.0, 0.0],
            "amount": [1000.0, 2000.0, 0.0],
            "quote_valid": [True] * 3,
            "trades_valid": [True] * 3,
        }
    )
    dates = np.array(["2020-01-02"] * 3, dtype="datetime64[D]")
    result = first_bar_features(
        raw, np.array([10.0, 20.0, 30.0]), np.array([2000.0, 10000.0, 5000.0]), dates
    )
    # First-window activity ratios .5 and .2 rank in that order.
    assert result[0, 5] > result[1, 5]
    raw["day_close"] = [999.0, 1.0, 100.0]
    raw["day_amount"] = [1e10, 1.0, 2e20]
    raw["bar_0945_amount"] = [1.0, 1e20, 1.0]
    np.testing.assert_array_equal(
        result,
        first_bar_features(
            raw,
            np.array([10.0, 20.0, 30.0]),
            np.array([2000.0, 10000.0, 5000.0]),
            dates,
        ),
    )
    assert np.isfinite(result).all() and (abs(result[:, :8]) <= 1).all()


def test_annual_purge_uses_label_knowledge_date_and_training_start():
    dates = np.array(
        ["2012-01-01", "2019-12-20", "2019-12-30", "2020-01-02"], dtype="datetime64[D]"
    )
    known = np.array(
        ["2012-01-10", "2019-12-31", "2020-01-08", "2020-01-13"], dtype="datetime64[D]"
    )
    y = np.ones(4)
    np.testing.assert_array_equal(
        annual_mask(dates, known, y, 2020, False), [True, True, False, False]
    )
    np.testing.assert_array_equal(
        annual_mask(dates, known, y, 2020, True), [False, True, False, False]
    )


def test_sharpe_block_bootstrap_keeps_duplicate_strategies_identical():
    from research_sharpe_uncertainty import simultaneous_sharpe_intervals

    rng = np.random.default_rng(123)
    ret = rng.normal(0.0004, 0.01, 400)
    frame = pd.DataFrame(
        {"a": ret, "duplicate": ret, "b": rng.normal(0.0002, 0.012, 400)}
    )
    result = simultaneous_sharpe_intervals(frame, draws=200, block_length=20)
    np.testing.assert_array_equal(result.loc["a"], result.loc["duplicate"])
    assert (
        np.isfinite(result).all().all()
        and (result.simultaneous_lower95 <= result.sharpe).all()
    )


def test_pretrade_nullable_validity_flags_and_missing_rows_are_imputed():
    raw = pd.DataFrame(
        {
            "open": [10.0, 20.0, np.nan],
            "close": [10.1, 20.0, np.nan],
            "high": [10.2, 20.0, np.nan],
            "low": [9.9, 20.0, np.nan],
            "shares": [100.0, 0.0, np.nan],
            "amount": [1000.0, 0.0, np.nan],
            "quote_valid": pd.array([True, True, None], dtype="boolean"),
            "trades_valid": pd.array([True, False, None], dtype="boolean"),
        }
    )
    dates = np.array(["2020-01-02"] * 3, dtype="datetime64[D]")
    result = first_bar_features(
        raw, np.array([10.0, 20.0, 30.0]), np.array([2000.0, 10000.0, 5000.0]), dates
    )
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:, -1], [0.0, 0.0, 1.0])


def test_path_preprocessing_owns_readonly_array_and_does_not_use_future_days():
    from pretrade_features import rank_with_daily_median

    raw = np.array(
        [
            [1.0, np.nan],
            [np.nan, np.nan],
            [3.0, np.nan],
            [100.0, 1.0],
            [200.0, 2.0],
            [300.0, 3.0],
        ]
    )
    raw.setflags(write=False)
    dates = np.array(["2020-01-02"] * 3 + ["2020-01-03"] * 3, dtype="datetime64[D]")
    result = rank_with_daily_median(raw, dates)
    np.testing.assert_array_equal(result[:3, 0], [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(result[:3, 1], 0.0)
    changed = raw.copy()
    changed[3:] *= -100
    np.testing.assert_array_equal(
        result[:3], rank_with_daily_median(changed, dates)[:3]
    )
    assert np.isfinite(result).all() and np.isnan(raw[1, 0])
