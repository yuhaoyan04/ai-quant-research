import numpy as np
import pandas as pd
import pytest

from index_build.style import METHODS, POOLS, backtest, execute_targets, maximize_expected_return, minimize_volatility, optimize, quarterly_schedule, select_pools
from index_build.style_cli import net_returns, performance


def test_optimizer_respects_cap_and_prefers_lower_variance():
    returns = np.array([[.01, .06, -.10], [-.01, -.06, .10], [.01, -.06, -.10], [-.01, .06, .10]])
    cfg = dict(covariance_shrinkage=.4, max_weight=.45, equal_weight_penalty=.15, turnover_penalty=.2)
    weights, _, residual = optimize(returns, np.zeros(3), cfg)
    assert np.isclose(weights.sum(), 1)
    assert weights.min() >= 0 and weights.max() <= .45
    assert weights[0] > weights[1] > weights[2]
    assert residual < 1e-8


def test_maximum_return_improves_forecast_at_equal_weight_risk():
    covariance = np.diag([.16, .04, .09])
    expected = np.array([.30, .10, .05])
    equal = np.full(3, 1 / 3)
    budget = np.sqrt(equal @ covariance @ equal)
    weights, _, residual = maximize_expected_return(expected, covariance, .65, budget)
    np.testing.assert_allclose(weights.sum(), 1)
    assert weights.min() >= 0 and weights.max() <= .65
    assert expected @ weights > expected @ equal
    assert np.sqrt(weights @ covariance @ weights) <= budget + 1e-7
    assert residual < 1e-7


def test_volatility_optimizer_matches_small_exhaustive_search():
    covariance = np.diag([.04, .12, .25])
    prior = np.array([.45, .35, .20])
    cap = .60
    cfg = dict(max_weight=cap, cap_weight_penalty=.15, turnover_penalty=.20)
    weights, _, residual = minimize_volatility(covariance, prior, cfg)
    a, b = np.meshgrid(np.linspace(0, cap, 301), np.linspace(0, cap, 301))
    grid = np.column_stack((a.ravel(), b.ravel(), (1 - a - b).ravel()))
    grid = grid[(grid >= 0).all(axis=1) & (grid <= cap).all(axis=1)]

    def objective(w):
        return (np.sqrt((w ** 2) @ covariance.diagonal())
                + .15 * ((w - cap) ** 2).sum(axis=-1) + .20 * ((w - prior) ** 2).sum(axis=-1))

    np.testing.assert_allclose(weights.sum(), 1)
    assert weights.min() >= 0 and weights.max() <= cap
    assert residual < 1e-5
    assert objective(weights) <= objective(grid).min()


def test_maximum_return_rejects_infeasible_risk_budget():
    with pytest.raises(ValueError, match='No feasible allocation'):
        maximize_expected_return(np.array([.2, .1]), np.diag([.09, .04]), .8, .01)


def test_active_return_calmar_and_information_ratio():
    portfolio = pd.Series([.02, -.01, .03, 0.])
    benchmark = pd.Series([.01, 0., .02, .01])
    metrics = performance(portfolio, benchmark)
    diff = portfolio - benchmark
    assert metrics['max_drawdown'] == pytest.approx(-.01)
    assert metrics['calmar'] == pytest.approx(metrics['cagr'] / .01)
    assert metrics['annual_active_return'] == pytest.approx(diff.mean() * 252)
    assert metrics['annual_tracking_error'] == pytest.approx(diff.std() * np.sqrt(252))
    assert metrics['annual_information_ratio'] == pytest.approx(metrics['annual_active_return'] / metrics['annual_tracking_error'])


def test_halt_freezes_existing_holdings_and_leaves_unused_cash():
    old = np.array([.35, .40, 0.])
    executable = np.array([True, False, False])
    np.testing.assert_allclose(execute_targets(old, np.array([.30, .20, .50]), executable), [.30, .40, 0.])
    np.testing.assert_allclose(execute_targets(old, np.array([.90, 0, .10]), executable), [.60, .40, 0.])


def test_close_rebalance_starts_earning_on_the_following_session():
    sessions = pd.date_range('2025-01-01', periods=5)
    market = pd.DataFrame({
        'trade_date': sessions.repeat(2), 'security_id': ['a', 'b'] * 5,
        'stock_return': [0, 0, .01, .01, .20, .10, .05, 0, 0, 0], 'tradeable': True,
        'unverified': False,
    })
    pools = pd.DataFrame({
        'effective_date': sessions[2], 'pool': np.repeat(POOLS, 2), 'security_id': ['a', 'b'] * 3,
        'signal_cap': 1., 'signal_close': 1.,
    })
    cfg = dict(risk_sessions=2, covariance_shrinkage=.4, max_weight=.75,
               equal_weight_penalty=.15, turnover_penalty=.2)
    daily, _ = backtest(market, pools, sessions, sessions[1], sessions[-1], cfg)
    assert len(daily) == len(POOLS) * len(METHODS) * 3
    equal = daily.loc[daily['pool'].eq('size') & daily['method'].eq('equal')]
    np.testing.assert_allclose(equal['gross_return'], [0, .025, 0])
    np.testing.assert_allclose(equal['gross_turnover'], [1, 0, 0])
    np.testing.assert_allclose(net_returns(equal, 15), [-.0015, .025, 0])


def test_quarterly_schedule_skips_exchange_holiday():
    days = pd.to_datetime(['2025-03-28', '2025-03-31', '2025-04-02', '2025-06-30', '2025-07-01'])
    assert quarterly_schedule(days, days[2], days[-1]) == [(days[1], days[2]), (days[3], days[4])]


def test_independent_momentum_can_select_outside_size_band(monkeypatch):
    sessions = pd.to_datetime(['2019-01-02', '2020-12-30', '2020-12-31', '2021-01-04'])
    stocks = ['large', 'mid_a', 'mid_b', 'small']
    market = pd.DataFrame({
        'trade_date': sessions.repeat(4), 'security_id': stocks * len(sessions),
        'available_date': sessions.repeat(4), 'observed_trade': True, 'tradeable': True, 'risk_valid': True,
        'quote': 10., 'circulating_shares': 100.,
    })
    reference = pd.DataFrame({
        'first_trade': sessions[0], 'exchange': 'sh', 'is_st': 0, 'size_observations': 126,
        'avg_size': [100, 50, 25, 10], 'avg_amount': [100, 100, 100, 100],
    }, index=pd.Index(stocks, name='security_id'))
    monkeypatch.setattr('index_build.style.review_universe', lambda *args, **kwargs: reference.copy())
    factors = pd.DataFrame({
        'trade_date': sessions[2], 'available_date': sessions[3], 'security_id': ['large', 'mid_b', 'small'],
        'momentum_60d': [.20, .05, .15], 'momentum_120d': [.25, .08, .20],
        'momentum_252d_skip21d': [.50, .10, .35], 'industry_broad_code': 'test',
    })
    config = dict(pool_scope='independent', universe_rank_min=2, universe_rank_max=3, members=2,
                  liquidity_fraction=1, risk_sessions=2, min_risk_coverage=1, momentum_weight=.7)
    picked, audit = select_pools(market, factors, sessions, [(sessions[2], sessions[3])], config)
    assert set(picked.loc[picked.pool.eq('size'), 'security_id']) == {'mid_a', 'mid_b'}
    assert set(picked.loc[picked.pool.eq('momentum'), 'security_id']) == {'large', 'small'}
    assert set(picked.pool) == {'size', 'momentum'}
    assert audit.set_index('pool_scope')['in_scope'].to_dict() == {'size': 2, 'momentum': 4}
