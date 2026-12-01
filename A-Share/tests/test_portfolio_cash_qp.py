from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import numpy as np
import pytest
from quant_research.portfolio_cash_qp import solve_cash_allocation
from quant_research.portfolio_risk_inputs import RiskInputs
from quant_research.intraday_backtest import Replay, Bar, Order, load_settings
import pandas as pd


def problem(mu, old=None, **kw):
    mu = np.array(mu, float)
    n = len(mu)
    return solve_cash_allocation(
        mu,
        np.eye(n) * 0.001,
        np.zeros(n),
        np.zeros(n) if old is None else np.array(old, float),
        buy_cost=0,
        sell_cost=0,
        liquidity_penalty=0,
        **kw
    )


def test_cash_qp_matches_analytic_interior_solution_and_prefers_cash_when_negative():
    r = problem([0.00008, 0.00008], buying_cash=1)
    np.testing.assert_allclose(r.weights, [0.1, 0.1], atol=2e-6)
    assert not r.fallback
    assert problem([-0.01, -0.01], buying_cash=1).weights.sum() < 1e-6


def test_real_holdings_cash_and_capacity_are_respected_together():
    r = problem(
        [0.01, 0.005], old=[0.2, 0.2], buying_cash=0.1, capacity=np.array([0.2, 0.2])
    )
    assert np.maximum(r.weights - [0.2, 0.2], 0).sum() <= 0.1 + 1e-6
    assert r.weights.sum() <= 0.5 + 1e-6
    r = problem([1, 1], buying_cash=1, capacity=np.array([0.03, 0.02]))
    np.testing.assert_allclose(r.weights, [0.03, 0.02], atol=1e-6)


def test_unavoidable_carried_name_violation_cannot_force_unfillable_liquidation():
    r = problem(
        [-0.1, -0.1],
        old=[0.5, 0.5],
        buying_cash=0,
        capacity=np.array([0.01, 0.01]),
        name_limit=np.array([0.1, 0.1]),
    )
    np.testing.assert_allclose(r.weights, [0.49, 0.49], atol=1e-6)


def test_relative_qp_keeps_fixed_stock_budget_and_rejects_bad_inputs():
    r = problem([0.01, 0.01], fully_invested=True)
    np.testing.assert_allclose(r.weights, [0.5, 0.5], atol=1e-6)
    with pytest.raises(ValueError):
        problem([np.nan])
    with pytest.raises(ValueError):
        problem([0.01], old=[1.1], buying_cash=0)


def test_risk_cache_never_uses_a_future_row():
    days = pd.bdate_range("2020-01-01", periods=70).to_numpy(dtype="datetime64[D]")
    a = np.ones((70, 1))
    h = RiskInputs(
        days,
        pd.Index(["a"]),
        a.copy() * 0.02,
        a.copy(),
        a.copy() * 0.0004,
        np.ones(70) * 0.0001,
        a.copy() * 1e7,
    )
    v = h.at(pd.Timestamp(days[65]).date(), ["a"])
    h.sigma[66:] = 9
    assert h.at(pd.Timestamp(days[65]).date(), ["a"])["sigma"][0] == v["sigma"][0]
    assert h.at(pd.Timestamp(days[65]).date(), ["unknown"])["adv"][0] == 0


DAY = date(2024, 1, 3)
SID = "sh.600000"


def order(side="buy", quantity=1000, limit=None):
    return Order(
        "o",
        SID,
        SID,
        side,
        quantity,
        DAY - timedelta(days=1),
        datetime.combine(DAY, time(14, 49)),
        datetime.combine(DAY, time(14, 45)),
        10.0,
        limit,
    )


def bar(*, volume=20000, high=10.1, low=9.9, vol=0.03, adv=1e7, price=10):
    return Bar(
        SID,
        SID,
        datetime.combine(DAY, time(14, 55)),
        volume,
        volume * price,
        low,
        high,
        True,
        True,
        9.0,
        11.0,
        False,
        False,
        vol,
        adv,
    )


def replay(**kw):
    settings = replace(
        load_settings(slippage="vwap_only"),
        max_participation=Decimal(".05"),
        average_fill_price=True,
        volatility_impact_coefficient=Decimal(".5"),
        **kw
    )
    return Replay(settings, initial_cash=Decimal("100000"))


def test_volatility_impact_is_nonzero_below_cap_and_scales_with_risk_and_adv():
    r = replay()
    r.begin(DAY)
    r.submit(order())
    (fill,) = r.execute([bar()])
    expected = 10000 * 0.5 * 0.03 * (2 / 3) * np.sqrt(1000 * 10 / 1e7)
    assert (
        float(fill.impact_bps) == pytest.approx(expected, rel=1e-12)
        and fill.impact_bps > 0
    )
    r2 = replay()
    r2.begin(DAY)
    r2.submit(order())
    (f2,) = r2.execute([bar(adv=4e7)])
    assert float(f2.impact_bps) == pytest.approx(expected / 2)


def test_impact_integral_is_parent_split_invariant_and_adverse_on_both_sides():
    r = replay()
    kw = dict(daily_volatility=0.03, average_daily_amount=1e7)
    p, _, _ = r._price("buy", 1000, 1000, 0, Decimal(10), Decimal(0), 20000, **kw)
    p1, _, _ = r._price("buy", 400, 1000, 0, Decimal(10), Decimal(0), 20000, **kw)
    p2, _, _ = r._price("buy", 600, 1000, 400, Decimal(10), Decimal(0), 20000, **kw)
    assert abs(p * 1000 - p1 * 400 - p2 * 600) <= Decimal(".02")
    sell, _, _ = r._price("sell", 1000, 1000, 0, Decimal(10), Decimal(0), 20000, **kw)
    assert sell < 10 < p


def test_touched_limit_stress_reduces_capacity_but_locked_limit_still_blocks():
    r = replay(touched_limit_capacity_fraction=Decimal(".5"))
    r.begin(DAY)
    r.submit(order())
    (f,) = r.execute([bar(high=11)])
    assert f.shares == 500
    r = replay(touched_limit_capacity_fraction=Decimal(".5"))
    r.begin(DAY)
    r.submit(order())
    assert not r.execute([bar(high=11, low=11, price=11)])
    assert r.events[-1].reason == "locked_limit"


def test_missing_impact_estimate_leaves_pending_and_does_not_make_up_a_fill():
    r = replay()
    r.begin(DAY)
    r.submit(order())
    assert not r.execute([bar(adv=None)])
    assert r.events[-1].reason == "missing_impact_inputs"
    assert r.cash == Decimal("100000.00")


def test_price_guard_can_cause_partial_fill_under_continuous_impact():
    r = replay()
    r.begin(DAY)
    r.submit(order(limit=10.03))
    (f,) = r.execute([bar(vol=0.05, adv=1e5)])
    assert 0 < f.shares < 1000 and f.price <= Decimal("10.03")


def test_qp_failure_retains_feasible_actual_holdings_and_is_marked_as_fallback(
    monkeypatch,
):
    import osqp
    from types import SimpleNamespace

    class Failure:
        def setup(self, **kw):
            pass

        def warm_start(self, **kw):
            pass

        def update_settings(self, **kw):
            pass

        def solve(self, **kw):
            return SimpleNamespace(
                x=None,
                info=SimpleNamespace(
                    status_val=7,
                    status="maximum iterations",
                    prim_res=0.01,
                    dual_res=0.02,
                    iter=20000,
                ),
            )

    monkeypatch.setattr(osqp, "OSQP", Failure)
    r = problem(
        [0.01, 0.02], old=[0.2, 0.2], buying_cash=0, capacity=np.array([0.1, 0.1])
    )
    assert r.fallback and r.retries == 1
    np.testing.assert_array_equal(r.weights, [0.2, 0.2])


def allocation_fixture():
    from types import SimpleNamespace
    from quant_research.close1d_allocation import PortfolioPolicy
    from quant_research.close5d_optimizer import CandidateScores

    a, b, c = "sh.600000", "sh.600001", "sh.600002"
    captured = []

    class Risk:
        def at(self, signal, names):
            captured.append(names)
            n = len(names)
            return dict(
                source_date=np.datetime64(signal),
                beta=np.ones(n),
                sigma=np.full(n, 0.03),
                residual=np.full(n, 0.0005),
                adv=np.full(n, 1e8),
                market_variance=0.0001,
            )

    book = SimpleNamespace(
        sleeves=[
            SimpleNamespace(positions={a: 100, c: 100}, cash=Decimal(8000)),
            SimpleNamespace(positions={b: 500}, cash=Decimal(10000)),
        ]
    )
    account = SimpleNamespace(
        day=DAY, prices={c: Decimal(10)}, cash=Decimal(18000), settings=load_settings()
    )
    today = {a: SimpleNamespace(instrument_id=a), c: SimpleNamespace(instrument_id=c)}
    policy = PortfolioPolicy(
        "rank",
        top_k=1,
        sleeves=2,
        weighting="joint_cash_qp",
        output_transform="raw",
        weight_score_source="raw",
    )
    scores = CandidateScores(pd.Index([a]), np.array([[0.01, 0, 0.0]]))
    liq = SimpleNamespace(amounts=lambda signal, names: np.full(len(names), 1e6))
    return a, b, c, captured, book, account, today, policy, scores, liq, Risk()


def test_optimizer_excludes_written_down_securities_and_counts_unselected_carried_risk():
    from quant_research.portfolio_allocation_v34 import allocation

    a, b, c, seen, book, account, today, policy, scores, liq, risk = (
        allocation_fixture()
    )
    signal = DAY - timedelta(days=1)
    w, trace = allocation(
        book,
        0,
        account,
        [a],
        today,
        Decimal(20000),
        Decimal(10000),
        None,
        signal,
        scores,
        policy,
        liq,
        risk,
        {signal: 0.005},
        lambda row: (Decimal(10), time(14, 45)),
        frozenset({b}),
    )
    assert (
        seen == [[a, c]]
        and 0 <= sum(w) <= 1
        and trace["qp_risk_source_date"] == str(signal)
    )


def test_optimizer_refuses_to_substitute_a_future_market_view_when_signal_date_is_missing():
    from quant_research.portfolio_allocation_v34 import allocation

    a, b, c, seen, book, account, today, policy, scores, liq, risk = (
        allocation_fixture()
    )
    signal = DAY - timedelta(days=1)
    with pytest.raises(ValueError, match="forecast"):
        allocation(
            book,
            0,
            account,
            [a],
            today,
            Decimal(20000),
            Decimal(10000),
            None,
            signal,
            scores,
            policy,
            liq,
            risk,
            {DAY: 0.005},
            lambda row: (Decimal(10), time(14, 45)),
            frozenset({b}),
        )
