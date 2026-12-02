"""Budget priority, executable cash, liquidity and common-score invariance."""

import numpy as np
import pytest
from quant_research.invested_allocation import solve_invested


def solve(mu, old=None, cash=1.0, reuse=True, **kwargs):
    mu = np.asarray(mu, float)
    n = len(mu)
    return solve_invested(
        mu,
        np.eye(n) * 0.0001,
        np.zeros(n),
        np.zeros(n) if old is None else np.asarray(old, float),
        kwargs.pop("buy_cap", np.ones(n)),
        kwargs.pop("sell_cap", np.ones(n)),
        kwargs.pop("name_cap", np.full(n, 1.0)),
        cash,
        kwargs.pop("target", 0.99),
        kwargs.pop("buy_cost", 0.0015),
        kwargs.pop("sell_cost", 0.0015),
        reuse_sales=reuse,
        **kwargs
    )


def test_negative_forecasts_cannot_purchase_low_turnover_by_not_investing():
    w, a = solve([-0.10, -0.20])
    assert w.sum() == pytest.approx(0.99, abs=2e-6)
    assert a["qp_budget_shortfall"] < 1e-8


def test_turnover_penalty_does_not_reduce_the_fixed_stock_budget():
    for penalty in [0.0, 0.1, 10.0]:
        w, _ = solve([0.01, 0.005], buy_cost=penalty, sell_cost=penalty)
        assert w.sum() == pytest.approx(0.99, abs=2e-6)


def test_constant_score_offset_cannot_change_weights_or_budget():
    a, _ = solve([0.02, 0.01, -0.01])
    b, _ = solve([-0.08, -0.09, -0.11])
    np.testing.assert_allclose(a, b, atol=2e-6, rtol=0)


def test_capacity_shortage_is_reported_and_cannot_be_fabricated():
    w, a = solve([0.01, 0.02], buy_cap=np.array([0.1, 0.2]))
    assert w.sum() == pytest.approx(0.3, abs=2e-6)
    assert a["qp_budget_shortfall"] == pytest.approx(0.69)
    assert (w <= np.array([0.1, 0.2]) + 2e-6).all()


def test_no_cash_does_not_assume_unsold_holdings_have_generated_proceeds():
    w, a = solve([0, 0.1], old=[0.99, 0], cash=0, reuse=False)
    assert w[1] <= 2e-6
    assert w.sum() == pytest.approx(0.99, abs=2e-6)


def test_actual_proceeds_mode_can_rotate_while_retaining_stock_exposure():
    a, _ = solve([0, 0.1], old=[0.98, 0], cash=0.02, reuse=False)
    b, d = solve([0, 0.1], old=[0.98, 0], cash=0.02, reuse=True)
    assert b[1] > a[1] + 0.5
    assert b.sum() == pytest.approx(0.99, abs=2e-6)
    assert (
        1.001 * np.maximum(b - np.array([0.98, 0]), 0).sum()
        - 0.999 * np.maximum(np.array([0.98, 0]) - b, 0).sum()
        <= 0.02 + 2e-6
    )


def test_unsellable_position_is_preserved_even_above_name_cap():
    w, a = solve(
        [0.01, 0.02],
        old=[0.8, 0.1],
        cash=0.1,
        sell_cap=np.array([0, 0.1]),
        name_cap=np.array([0.1, 0.9]),
    )
    assert w[0] >= 0.8 - 2e-6 and w.sum() <= 0.99 + 2e-6


def test_zero_signal_buy_capacity_keeps_existing_inventory_without_new_buys():
    w, a = solve([0, 0], old=[0.6, 0.2], cash=0.2, buy_cap=np.zeros(2))
    np.testing.assert_allclose(w, [0.6, 0.2], atol=2e-6)
    assert a["qp_budget_shortfall"] == pytest.approx(0.19)


def test_budget_floor_cannot_liquidate_inventory_beyond_sell_capacity():
    w, a = solve(
        [-0.5, -0.5],
        old=[0.5, 0.4],
        cash=0.1,
        target=0.1,
        sell_cap=np.array([0.01, 0.01]),
    )
    assert w.sum() == pytest.approx(0.88, abs=2e-6)
    assert a["qp_unavoidable_stock_excess"] == pytest.approx(0.78)


def test_capacity_members_filters_thin_names_before_ranking_without_future_volume():
    from types import SimpleNamespace as S
    from quant_research.invested_allocation import capacity_members

    policy = S(
        top_k=4,
        adaptive_min=2,
        adaptive_step=1,
        stock_budget=0.99,
        overlap_rank_bonus=0,
    )
    sleeve = S(positions={}, last_target_size=None)
    book = S(sleeves=[sleeve])
    amounts = {"a": 200.0, "b": 200.0, "c": 2000.0, "d": 2000.0}
    liquid = S(amounts=lambda signal, names: np.array([amounts[n] for n in names]))
    today = {n: S(price=1.0, future_window_volume=1.0) for n in amounts}
    args = (
        list(amounts),
        sleeve,
        policy,
        book,
        0,
        100.0,
        S(prices={}),
        today,
        None,
        liquid,
        lambda row: (row.price, None),
    )
    count, names, coverage = capacity_members(*args)
    assert count == 2 and names == ["c", "d"] and coverage == pytest.approx(1.0)
    today["a"].future_window_volume = 1e15
    assert capacity_members(*args) == (count, names, coverage)


def test_capacity_members_accounts_for_other_sleeves_name_exposure():
    from types import SimpleNamespace as S
    from quant_research.invested_allocation import capacity_members

    p = S(
        top_k=2,
        adaptive_min=2,
        adaptive_step=1,
        stock_budget=0.99,
        overlap_rank_bonus=0,
    )
    sleeve = S(positions={}, last_target_size=None)
    # a already consumes the entire account cap through another sleeve.
    book = S(sleeves=[sleeve, S(positions={"a": 2})])
    today = {n: S(price=1.0) for n in ["a", "b", "c"]}
    liquid = S(amounts=lambda signal, names: np.full(len(names), 10000.0))
    _, names, _ = capacity_members(
        ["a", "b", "c"],
        sleeve,
        p,
        book,
        0,
        2.0,
        S(prices={}),
        today,
        None,
        liquid,
        lambda row: (row.price, None),
        nav=100.0,
    )
    assert names == ["b", "c"]


def test_attainable_budget_matches_independent_linear_program():
    from scipy.optimize import linprog

    rng = np.random.default_rng(20261202)
    for reuse in [False, True]:
        for _ in range(12):
            n = 5
            old = rng.dirichlet(np.ones(n)) * rng.uniform(0.1, 0.9)
            bc = rng.uniform(0, 0.3, n)
            sc = np.minimum(old, rng.uniform(0, 0.3, n))
            limit = rng.uniform(0.05, 0.5, n)
            cash = 1 - old.sum()
            lo = np.maximum(0, old - sc)
            hi = np.maximum(lo, np.minimum(limit, old + bc))
            sell = 0.999 if reuse else 0.0
            rhs = max(0.99, lo.sum())
            lp = linprog(
                np.r_[-np.ones(n), np.zeros(2 * n)],
                A_ub=np.vstack(
                    [
                        np.r_[np.ones(n), np.zeros(2 * n)],
                        np.r_[np.zeros(n), np.full(n, 1.001), np.full(n, -sell)],
                    ]
                ),
                b_ub=[rhs, cash],
                A_eq=np.c_[np.eye(n), -np.eye(n), np.eye(n)],
                b_eq=old,
                bounds=[*zip(lo, hi), *zip(np.zeros(n), bc), *zip(np.zeros(n), sc)],
                method="highs",
            )
            assert lp.success
            w, a = solve(
                np.zeros(n), old, cash, reuse, buy_cap=bc, sell_cap=sc, name_cap=limit
            )
            assert a["qp_attainable_stock_budget"] == pytest.approx(-lp.fun, abs=1e-7)
            assert w.sum() == pytest.approx(-lp.fun, abs=2e-6)


def test_fixed_budget_policy_cannot_silently_use_the_free_cash_allocator():
    from types import SimpleNamespace as S
    from quant_research.portfolio_allocation_v34 import allocation

    with pytest.raises(ValueError, match="validated invested allocation adapter"):
        allocation(
            None,
            0,
            None,
            [],
            {},
            0,
            0,
            None,
            None,
            None,
            S(stock_budget=0.99),
            None,
            None,
            {},
            None,
        )
