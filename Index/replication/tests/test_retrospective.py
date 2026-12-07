from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from index_build.retrospective import cost_project_target, paired_metrics


def test_projection_trades_less_when_costs_rise_and_preserves_risk_contract():
    n = 200
    b = np.full(n, 1/n)
    a = np.r_[np.full(n//2, .0005), np.full(n//2, -.0005)]
    h = np.ones((n, 1))
    beta = np.ones(n)
    root = np.array([np.linspace(-.04, .04, n)])
    d = np.full(n, .0004)
    low, _ = cost_project_target(b, a, b, h, beta, root, d, np.zeros(n))
    high, _ = cost_project_target(b, a, b, h, beta, root, d, np.full(n, .02))
    assert np.abs(high-b).sum() < np.abs(low-b).sum()
    for w in [low, high]:
        active = w-b
        assert w.min() >= 0
        assert abs(w.sum()-1) < 1e-8
        assert np.abs(active).sum()/2 <= .05+1e-7
        assert np.sqrt(252*(np.square(root @ active).sum()+d @ active**2)) <= .008+1e-7


def test_projection_rejects_nonfinite_risk_instead_of_filling_missing_variance():
    b = np.full(10, .1)
    with pytest.raises(ValueError, match='Finite'):
        cost_project_target(b, np.zeros(10), b, np.ones((10, 1)), np.ones(10),
                            np.zeros((1, 10)), np.full(10, np.nan), np.zeros(10))


def test_paired_metrics_are_calendar_aligned_and_use_arithmetic_excess_for_ir():
    dates = pd.bdate_range('2023-01-02', periods=80).strftime('%Y-%m-%d')
    r = np.tile([-.001, .001], 40)
    alpha = np.tile([.0002, .0001], 40)
    base = pd.DataFrame(dict(trade_date=dates, strategy='passive', net_return=r,
                             turnover_one_way=.01, cost_fraction=.00001))
    active = base.assign(strategy='active', net_return=r+alpha)
    metrics = paired_metrics(pd.concat([base, active]), 'passive', start=dates[0], end=dates[-1], label='test')
    row = metrics.set_index('strategy').loc['active']
    assert row.active_sharpe == pytest.approx(np.sqrt(252)*alpha.mean()/alpha.std(ddof=1))
    broken = pd.concat([base, active.iloc[:-1]])
    with pytest.raises(ValueError, match='same finite return calendar'):
        paired_metrics(broken, 'passive', start=dates[0], end=dates[-1], label='test')


def test_dynamic_target_builder_gets_prior_close_holdings_and_cannot_see_open(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
    from check_cost_aware_execution import synthetic_market
    from study_index_execution import replay
    from index_build.execution_costs import CostModel

    targets, market, official = synthetic_market('persistent')
    captured = []

    def builder(day, strategy, holding, cash, instruments):
        captured.append((day, strategy, holding.copy(), cash))
        return targets.loc[targets.trade_date.eq(day) & targets.strategy.eq(strategy)].set_index(
            'security_id').target_weight.reindex(instruments).to_numpy()

    replay(targets, market, official, 'open', 0, cost_model=CostModel(),
           prior_close_sizing=True, target_builder=builder)
    original = [(d,s,h.copy(),c) for d,s,h,c in captured]
    captured.clear()
    first = official.index[0]
    changed = dict(market)
    changed[first] = market[first].assign(open=market[first].open*1.02)
    replay(targets, changed, official, 'open', 0, cost_model=CostModel(),
           prior_close_sizing=True, target_builder=builder)
    for a,b in zip(original[:2], captured[:2], strict=True):
        assert a[:2] == b[:2]
        np.testing.assert_array_equal(a[2], b[2])
        assert a[3] == b[3]


def test_delisted_untradeable_position_is_written_down_without_creating_cash(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
    from check_cost_aware_execution import synthetic_market
    from study_index_execution import replay
    from index_build.execution_costs import CostModel

    targets, market, official = synthetic_market('persistent')
    dates = list(official.index)
    day = dates[2]  # No orders on this day.
    result = replay(targets, market, official, 'open', 0, cost_model=CostModel(), prior_close_sizing=True,
                    delisting_zero_marks={'asset-000': day})
    for _, part in result.groupby('strategy'):
        part = part.set_index('trade_date')
        assert part.at[day, 'delisting_write_down_cny'] > 0
        assert part.at[day, 'cash_cny'] == part.at[dates[1], 'cash_cny']
        assert part.loc[dates[3]:, 'delisting_write_down_cny'].sum() == 0


def test_delisting_policy_requires_matching_archived_issuer_bytes(tmp_path, monkeypatch):
    from hashlib import sha256
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
    import study_retrospective_enhancement as study

    monkeypatch.setattr(study, 'STOCKS', tmp_path / 'processed')
    content = b'synthetic dated issuer notice'
    rows = pd.DataFrame([dict(security_id='sh.600000', published_on='2024-06-01',
        closed_on='2024-06-03', source_url='https://example.test/123.PDF', title='synthetic notice',
        pdf_sha256=sha256(content).hexdigest())])
    for v in ('v1', 'v2'):
        root = tmp_path / 'a_share_full' / f'delisting_notices_research_{v}'
        (root / 'notices').mkdir(parents=True)
        (root / 'notices/123.pdf').write_bytes(content)
        rows.to_csv(root / 'listing_notices.csv', index=False)
    market = {'2024-06-01': pd.DataFrame(dict(instrument_id=['sh.600000'], security_id=['stable-id']))}
    dates, evidence = study.delisting_valuation_policy(market)
    assert dates == {'stable-id': '2024-06-03'}
    assert len(evidence) == 1
    assert not evidence.cash_settlement.any()
    for v in ('v1', 'v2'):
        (tmp_path / 'a_share_full' / f'delisting_notices_research_{v}/notices/123.pdf').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Missing verified issuer PDF'):
        study.delisting_valuation_policy(market)
