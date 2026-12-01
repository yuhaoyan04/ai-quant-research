import numpy as np
import pandas as pd
import pytest

from quant_research.daily_factors import compute, point_factors, smooth_average, window_factors


def traded_bars(n):
    sessions = np.arange(n)
    close = 10 * 1.01 ** sessions
    return pd.DataFrame({
        "security_id": "sh.600000", "session_id": sessions, "qfq_segment_start_session": 0,
        "close": close, "high": close * 1.02, "low": close * 0.99, "qfq_log_scale": 0.0,
        "amount": 1e8, "volume": 1e6, "turnover_ratio": 0.02, "float_shares_est": 5e7,
        "pe_ttm": 10.0, "pb_mrq": 2.0, "ps_ttm": 3.0, "pcf_ncf_ttm": 5.0,
    })


def test_ratio_proxies_preserve_signed_income_and_mask_invalid_denominators():
    bars = traded_bars(2)
    bars.loc[1, ["pe_ttm", "pb_mrq", "pcf_ncf_ttm"]] = [-10, -2, 0]
    factors = point_factors(bars)

    assert factors["earnings_yield_ttm"].tolist() == pytest.approx([0.1, -0.1])
    assert factors["net_margin_proxy"].tolist() == pytest.approx([0.3, -0.3])
    assert factors["roe_proxy"][0] == pytest.approx(0.2)
    assert np.isnan(factors["roe_proxy"][1])
    assert np.isnan(factors["net_cashflow_yield_ttm"][1])
    assert factors["net_cashflow_to_earnings_proxy"][0] == 2
    assert factors["float_mcap_est"][0] == 500_000_000


def test_adjusted_rolling_factors_are_scale_invariant_and_restart_after_gaps():
    bars = traded_bars(255)
    after_split = bars.index >= 120
    bars.loc[after_split, ["close", "high", "low"]] /= 2
    bars.loc[after_split, "qfq_log_scale"] = np.log(2)
    actual = window_factors(bars)
    before = window_factors(bars.iloc[:130])
    for name, values in before.items():
        np.testing.assert_allclose(values, actual[name][:130], equal_nan=True)

    assert actual["momentum_20d"][-1] == pytest.approx(1.01 ** 20 - 1)
    assert actual["momentum_252d_skip21d"][-1] == pytest.approx(1.01 ** 231 - 1)
    assert actual["reversal_1d"][120] == pytest.approx(-0.01)
    assert actual["volatility_60d"][-1] == pytest.approx(0, abs=1e-12)
    assert actual["rsi_14d"][-1] == 100
    assert actual["amihud_20d"][-1] == pytest.approx(0.01)
    assert actual["parkinson_volatility_20d"][-1] == pytest.approx(np.log(1.02 / 0.99) / np.sqrt(4 * np.log(2)))

    bars.loc[253:, "session_id"] += 1
    broken = compute(bars)
    assert np.isnan(broken["reversal_1d"][253])
    assert broken["reversal_1d"][254] == pytest.approx(-0.01)
    assert np.isnan(broken["momentum_20d"][254])


def test_recursive_average_uses_sma_seed():
    actual = smooth_average(np.array([np.nan, 2.0, 4.0, 6.0, 8.0]), 2, 0.5)
    np.testing.assert_allclose(actual, [np.nan, np.nan, 3.0, 4.5, 6.25], equal_nan=True)
