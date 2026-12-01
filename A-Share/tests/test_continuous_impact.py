from dataclasses import replace
from decimal import Decimal as D
from math import sqrt
import pytest
from quant_research.intraday_backtest import Replay, load_settings


def replay(k=20):
    return Replay(
        replace(
            load_settings(slippage="vwap_with_impact"),
            max_participation=D(".05"),
            average_fill_price=True,
            smooth_impact_bps=D(k),
        )
    )


def test_continuous_impact_positive_below_capacity():
    r = replay()
    _, impact, overflow = r._price("buy", 1000, 5000, 0, D(10), D(0), 100000)
    assert overflow == 0
    assert float(impact) == pytest.approx(20 * 2 / 3 * sqrt(0.01))


def test_integral_is_invariant_to_order_splitting():
    r = replay()
    _, total, _ = r._price("buy", 5000, 5000, 0, D(10), D(0), 100000)
    _, a, _ = r._price("buy", 2000, 5000, 0, D(10), D(0), 100000)
    _, b, _ = r._price("buy", 3000, 5000, 2000, D(10), D(0), 100000)
    assert float(total * 5000) == pytest.approx(float(a * 2000 + b * 3000))
    assert b > a


def test_cost_increases_smoothly_and_for_both_sides():
    r = replay()
    last = 0
    for q in [100, 200, 1000, 4999, 5000]:
        p, impact, _ = r._price("buy", q, 5000, 0, D(10), D(0), 100000)
        sell, _, _ = r._price("sell", q, 5000, 0, D(10), D(0), 100000)
        assert impact > last and p > D(10) > sell
        last = impact


@pytest.mark.parametrize("k", ["NaN", "Infinity", "-1", "1001"])
def test_reject_bad_impact_scenario(k):
    with pytest.raises(ValueError):
        replay(k)


def test_missing_volume_is_not_silently_priced():
    with pytest.raises(ValueError):
        replay()._price("buy", 100, 5000, 0, D(10), D(0))
