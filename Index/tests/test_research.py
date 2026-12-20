import numpy as np
import pytest
from index_research.research import (
    fill_fee_only,
    fee_rates,
    ResearchAccount,
    solve_research,
    liquidate_ended,
)


def test_only_historical_fees_are_charged_and_cash_is_exact():
    h, c, b, s, f = fill_fee_only(
        np.array([0.0, 0.0]), 1e9, np.array([0.6, 0.4]), "2024-01-02"
    )
    rate, _ = fee_rates("2024-01-02")
    assert np.isclose(h.sum(), 1e9 / (1 + rate)) and abs(c) < 1e-6
    assert np.isclose(f.sum(), h.sum() * rate) and np.allclose(h / h.sum(), [0.6, 0.4])
    # No volume, volatility, suspension or limit-price input can suppress an order.
    h2, c2, b2, s2, f2 = fill_fee_only(h, c, np.array([0.0, 1.0]), "2024-01-03")
    buy, sell = fee_rates("2024-01-03")
    assert np.isclose(f2.sum(), b2.sum() * buy + s2.sum() * sell)
    assert np.isclose(h2.sum() + c2, h.sum() + c - f2.sum())


def test_fee_regime_changes_and_no_spread():
    assert np.allclose(fee_rates("2020-01-02"), [0.0003887, 0.0013887])
    assert np.allclose(fee_rates("2023-08-28"), [0.0003641, 0.0008641])


def test_terminated_stock_cannot_be_bought_back_by_stale_target():
    target = np.array([0.8, 0.2])
    result = liquidate_ended(
        target, np.array([100.0, 0.0]), 0.0, np.ones(2), [False, True]
    )
    assert result.tolist() == [0.8, 0.0] and target.tolist() == [0.8, 0.2]
    result = liquidate_ended(
        None, np.array([80.0, 20.0]), 0.0, np.ones(2), [False, True]
    )
    assert result.tolist() == [0.8, 0.0]


def test_overnight_belongs_to_old_book_and_account_reconciles():
    ac = ResearchAccount("x", np.array([100.0, 0.0]), 0.0)
    row = ac.step("2024-01-02", [1.1, 1.0], [1.0, 1.2], [0.0, 1.0])
    assert np.isclose(row["overnight_pnl_cny"], 10)
    assert np.isclose(row["nav"], 100 + 10 + row["intraday_pnl_cny"] - row["fees_cny"])
    with pytest.raises(ValueError):
        ac.step("2024-01-03", [np.nan, 1.0], [1.0, 1.0])


def test_solver_uses_linear_fees_and_has_no_adv_gate():
    n = 6
    b = np.full(n, 1 / n)
    root = np.full((1, n), 0.01)
    d = np.full(n, 0.0001)
    w, p = solve_research(
        b,
        b,
        np.linspace(-0.001, 0.001, n),
        np.ones((n, 1)),
        np.ones(n),
        root,
        d,
        "2024-01-02",
        risk_cap=0.03,
        share=0.1,
        name=0.05,
    )
    assert w is not None, p
    assert w[-1] > w[0] and w.sum() <= 1 + 1e-10 and p["forecast_te"] <= 0.03 + 1e-7
