import numpy as np
import pandas as pd

from index_build import csi1000
from index_build.replication import Rule


def test_month_end_close_only_changes_the_next_session(monkeypatch):
    monkeypatch.setitem(csi1000.RULES, csi1000.CODE, Rule('sample', 2, .8, .9, 1, 2))
    sessions = pd.DatetimeIndex(['2026-08-31', '2026-09-01', '2026-09-30', '2026-10-02'])
    market = pd.DataFrame({'trade_date': [sessions[0], sessions[0]], 'security_id': ['a', 'b'],
                           'instrument_id': ['x', 'y'], 'mark': [10., 20.]})
    snapshots = pd.DataFrame({'weight_as_of': [sessions[0], sessions[0]], 'instrument_id': ['x', 'y'],
                              'official_weight': [.2, .8], 'source': ['archive', 'archive']})
    reviews = pd.DataFrame({'index_code': ['review_membership'], 'effective_date': [sessions[2]],
                            'basket_source': ['regular review']})
    ticker_map = pd.Series(['a', 'b'], index=['x', 'y'])
    results = csi1000.monthly_baskets(market, sessions, sessions[0], sessions[-1], snapshots, reviews, ticker_map)
    anchored = results.loc[results['effective_date'].eq(sessions[1])]
    assert not results['effective_date'].eq(sessions[0]).any()
    assert anchored['weight_reference_date'].eq(sessions[0]).all()
    np.testing.assert_allclose(anchored['start_shares'], [.02, .04])

    reviews['effective_date'] = sessions[1]
    result = csi1000.monthly_baskets(market, sessions, sessions[0], sessions[-1], snapshots, reviews, ticker_map)
    assert result['basket_source'].tolist() == ['regular review']


def test_weight_audit_compares_the_union_and_resolves_old_tickers():
    day = pd.Timestamp('2026-01-30')
    weights = pd.DataFrame({'trade_date': [day, day], 'security_id': ['a', 'b'], 'index_code': ['rules', 'rules'],
                            'instrument_id': ['a-new', 'b'], 'replica_weight': [.6, .4]})
    reference = pd.DataFrame({'weight_as_of': [day, day], 'instrument_id': ['a-old', 'c'],
                              'official_weight': [.8, .2], 'source': ['archive', 'archive']})
    detail, summary = csi1000.weight_audit(weights, reference, pd.Series({'a-old': 'a', 'c': 'c'}))
    assert len(detail) == 3
    assert summary['overlap'].iat[0] == 1
    np.testing.assert_allclose(summary.loc[0, ['official_weight_covered', 'active_share']].astype(float), [.8, .4])


def test_review_carries_observed_ratios_and_scales_new_shares():
    day = pd.Timestamp('2026-05-29')
    proxy = pd.DataFrame({'security_id': ['a', 'b', 'c'], 'weight_reference_date': day,
                          'start_shares': [1., 1., 1.], 'share_source': 'band'})
    old = pd.DataFrame({'weight_as_of': day, 'official_weight': [.2, .8]})
    prices = pd.DataFrame({'mark': [10., 20., 10.]}, index=['a', 'b', 'c'])
    market = prices.rename_axis('security_id').reset_index().assign(trade_date=day)
    updated = csi1000.carry_review_weights(proxy, old, pd.Index(['a', 'b']), market, prices)
    np.testing.assert_allclose(updated['start_weight'], np.array([.2, .8, .3]) / 1.3)
    assert updated['formation_snapshot_date'].eq(day).all()
