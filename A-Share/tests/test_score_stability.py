import numpy as np
import pytest
from quant_research.score_stability import causal_rank_smooth


def test_smoothing_uses_only_same_security_past_and_available_weights():
    dates = np.array(
        [
            "2020-01-02",
            "2020-01-02",
            "2020-01-03",
            "2020-01-03",
            "2020-01-06",
            "2020-01-06",
        ],
        dtype="datetime64[D]",
    )
    ids = ["a", "b"] * 3
    x = np.array([1.0, -1.0, 0.0, 1.0, -1.0, 0.0])
    actual = causal_rank_smooth(x, dates, ids)
    np.testing.assert_allclose(
        actual, [1, -1, 0.3 / 0.9, (0.6 - 0.3) / 0.9, -0.6 + 0.1, 0.3 - 0.1]
    )
    # Appending future observations must never change a historical output.
    np.testing.assert_array_equal(
        actual[:4], causal_rank_smooth(x[:4], dates[:4], ids[:4])
    )
    x[-2:] = [1e6, -1e6]
    np.testing.assert_array_equal(actual[:4], causal_rank_smooth(x, dates, ids)[:4])


def test_missing_stock_sessions_do_not_extend_the_lookback():
    dates = np.array(
        ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"],
        dtype="datetime64[D]",
    )
    # Other stocks retain the market calendar while a is absent.
    np.testing.assert_allclose(
        causal_rank_smooth([1, 0, 0, -1, 1], dates, ["a", "b", "b", "a", "a"]),
        [1, 0, 0, -1, (0.6 - 0.3) / 0.9],
    )
    np.testing.assert_allclose(
        causal_rank_smooth([1, 0, -1], dates[:3], ["a", "b", "a"]),
        [1, 0, (-0.6 + 0.1) / 0.7],
    )


def test_rejects_reversed_dates_duplicate_keys_and_nonfinite_signals():
    with pytest.raises(ValueError):
        causal_rank_smooth([1, 2], ["2020-01-03", "2020-01-02"], ["a", "a"])
    with pytest.raises(ValueError):
        causal_rank_smooth([1, 2], ["2020-01-02"] * 2, ["a", "a"])
    with pytest.raises(ValueError):
        causal_rank_smooth([np.inf], ["2020-01-02"], ["a"])
