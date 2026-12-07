from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from index_build.retrospective import cost_project_target, paired_metrics, expanding_variance_calibration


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


def test_variance_calibration_cannot_use_unmatured_labels_or_equal_day_outcomes():
    forecasts=pd.DataFrame(dict(trade_date=['2020-01-02','2020-01-10'],
        label_end=['2020-01-20','2020-01-30'],forecast_variance=[1.,1.],realized_variance=[4.,100.]))
    requests=pd.DataFrame(dict(trade_date=['2020-01-21','2020-01-22','2020-02-03'],
        risk_date=['2020-01-20','2020-01-21','2020-01-31']))
    result=expanding_variance_calibration(forecasts,requests)
    assert result.variance_multiplier.tolist()==[1.,4.,52.]
    changed=forecasts.copy();changed.loc[1,'realized_variance']=100000.
    repeated=expanding_variance_calibration(changed,requests)
    np.testing.assert_array_equal(repeated.variance_multiplier.iloc[:2],result.variance_multiplier.iloc[:2])
    assert result.matured_windows.tolist()==[0,1,2]


def test_exact_style_neutrality_removes_style_bet_without_breaking_risk_bounds():
    n=200
    b=np.full(n,1/n)
    style=np.linspace(-1,1,n)[:,None]
    aim=.0003*np.sign(style[:,0])+.0001*np.tile([-1.,1.],n//2)
    args=(b,aim,b,np.ones((n,1)),np.ones(n),np.zeros((1,n)),np.full(n,.0004),np.zeros(n))
    ordinary,_=cost_project_target(*args)
    neutral,_=cost_project_target(*args,neutral_exposure=style)
    assert abs(style[:,0] @ (ordinary-b))>1e-3
    assert abs(style[:,0] @ (neutral-b))<1e-7
    assert neutral.min()>=0 and abs(neutral.sum()-1)<1e-8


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


def test_account_observer_reconciles_stock_contributions_and_cannot_mutate_ledger(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
    from check_cost_aware_execution import synthetic_market
    from study_index_execution import replay
    from index_build.execution_costs import CostModel
    targets,market,official=synthetic_market('persistent')
    baseline=replay(targets,market,official,'open',0,cost_model=CostModel(),prior_close_sizing=True)
    seen=[]
    def observe(day,strategy,instruments,prior,pnl,cost):
        seen.append((day,strategy,pnl.sum()-cost))
        prior[:]=0;pnl[:]=0
    observed=replay(targets,market,official,'open',0,cost_model=CostModel(),prior_close_sizing=True,
                    account_observer=observe)
    pd.testing.assert_frame_equal(baseline,observed)
    journal=pd.DataFrame(seen,columns=['trade_date','strategy','reconciled_return'])
    check=observed.merge(journal,on=['trade_date','strategy'],validate='one_to_one')
    np.testing.assert_allclose(check.net_return,check.reconciled_return,rtol=0,atol=1e-12)


def test_provider_intervals_check_security_and_do_not_confuse_other_indices(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
    from fetch_early_membership import intervals
    payload=('''<title>example(600373)</title><table>
      <tr><td>CSI 1000</td><td>399852</td><td>2014-10-17</td><td>2014-12-15</td></tr>
      <tr><td>CSI 1000</td><td>000852</td><td>2014-10-17</td><td>2014-12-15</td></tr>
      <tr><td>CSI 500</td><td>000905</td><td>2014-12-15</td><td></td></tr>
      </table>''').encode()
    assert intervals(payload,'sh.600373')==[('2014-10-17','2014-12-15')]
    with pytest.raises(ValueError,match='requested security'):
        intervals(payload,'sh.600374')


def test_conflicting_provider_exit_date_requires_explicit_rule_inference(tmp_path):
    import json
    from hashlib import sha256
    from index_build.early_membership import validated_reviews
    archive=tmp_path/'archive';provider=tmp_path/'provider'
    original=archive/'source/regular-rebalances';original.mkdir(parents=True)
    (archive/'replication').mkdir();(provider/'source').mkdir(parents=True)
    notice=original/'original.json'
    notice.write_text(json.dumps({'data':{'publishDate':'2014-12-01','content':'2014年12月15日调整'}}))
    (original/'manifest.json').write_text(json.dumps({'source_files':{'original.json':{'sha256':sha256(notice.read_bytes()).hexdigest()}}}))
    pd.DataFrame([dict(index_code='000852',notice_id='original',announcement_date='2014-12-01',
        effective_date='2014-12-15',prior_snapshot_date='2014-11-28',post_effective_snapshot_date='2014-12-31')]).to_csv(
        archive/'replication/official_regular_review_coverage.csv',index=False)
    launch=tmp_path/'launch.json';launch.write_text(json.dumps({'data':{'id':2998,'publishDate':'2014-09-18',
        'content':'扣除中证800指数样本股'}}))
    before=[f'sh.{600000+i}' for i in range(1000)];after=before[1:]+['sh.601000']
    weights=pd.DataFrame(dict(weight_as_of=['2014-11-28']*1000+['2014-12-31']*1000,
                              instrument_id=before+after))
    records={}
    for sid,rows in [('sh.600000',[('000852','2014-10-17','2014-12-16'),('000905','2014-12-15','2015-06-15')]),
                     ('sh.601000',[('000852','2014-12-15','')])]:
        html=f'<title>example({sid.split(".")[-1]})</title><table>'
        for index,start,end in rows:html+=f'<tr><td>index</td><td>{index}</td><td>{start}</td><td>{end}</td></tr>'
        raw=html.encode();(provider/'source'/f'{sid}.html').write_bytes(raw)
        records[sid]=dict(source_sha256=sha256(raw).hexdigest(),source_url='https://example.test/')
    (provider/'provider_records.json').write_text(json.dumps(records))
    exact,checks=validated_reviews(archive,weights,provider,launch)
    assert not exact and not checks.accepted.all()
    inferred,checks=validated_reviews(archive,weights,provider,launch,allow_exclusion_inference=True)
    assert len(inferred['2014-12-15'])==1000
    assert checks.rule_inferred_date.sum()==1
    assert not checks.original_official_annex.any()
    assert '2014-12-16' in checks.loc[checks.instrument_id.eq('sh.600000'),'raw_intervals'].item()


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
