import numpy as np
import pandas as pd
import pytest

from quant_research.daily_factors_v2 import BLOCKED, FACTORS, compute, drawdown


def test_drawdown_respects_peak_order_and_segment_boundaries():
    prices = np.log([10., 8., 12., 9., 10., 4., 5.])
    offsets = np.array([0, 1, 2, 3, 0, 1, 2])
    actual = drawdown(prices, offsets, 3)
    np.testing.assert_allclose(actual, [np.nan, np.nan, 0.2, 0.25, np.nan, np.nan, 0.6], equal_nan=True)


def test_market_extensions_apply_complete_windows_and_exclude_unverified_fields():
    n = 250
    days = np.arange(n)
    market = 0.001 + 0.005 * np.sin(days)
    prices = 10 * (1 + 2 * market).cumprod()
    bars = pd.DataFrame({
        "security_id": "sh.600000", "session_id": days, "qfq_segment_start_session": 0,
        "open": prices / 1.001, "high": prices * 1.01, "low": prices * 0.99, "close": prices,
        "qfq_log_scale": 0.0, "volume": 1e6, "amount": 1e7, "turnover_ratio": 0.01,
    })
    bars.loc[225, "turnover_ratio"] = 5
    factors = compute(bars, market)
    earlier = compute(bars.iloc[:245], market)
    for name, values in earlier.items():
        np.testing.assert_allclose(values, factors[name][:245], equal_nan=True)

    assert set(FACTORS).isdisjoint(BLOCKED)
    assert factors["market_beta_60d"][-1] == pytest.approx(2)
    assert factors["market_residual_vol_60d"][-1] == pytest.approx(0, abs=1e-8)
    assert factors["momentum_240d"][-1] == pytest.approx(prices[-1] / prices[-241] - 1)
    assert factors["reversal_intraday_1d"][-1] == pytest.approx(-0.001)
    assert np.isnan(factors["float_mcap_est"][225])
    assert np.isnan(factors["turnover_mean_20d"][244])
    assert factors["turnover_mean_20d"][245] == pytest.approx(0.01)
