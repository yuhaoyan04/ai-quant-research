from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from index_build.replication import calculate
from index_build.rules_replay import a50_members, compare, schedule, temporary_replacements


def test_review_calendar_switch_and_launch_cutoff():
    sessions = pd.bdate_range('2006-01-04', '2015-07-01')
    plan = {effective: (cutoff, prior, regular) for cutoff, prior, effective, regular in schedule(sessions, sessions[-1])}
    assert plan[pd.Timestamp('2013-07-01')][:2] == (pd.Timestamp('2013-04-30'), pd.Timestamp('2013-06-28'))
    assert plan[pd.Timestamp('2013-12-16')][:2] == (pd.Timestamp('2013-10-31'), pd.Timestamp('2013-12-13'))
    assert plan[pd.Timestamp('2014-10-17')] == (pd.Timestamp('2014-08-31'), pd.Timestamp('2014-10-16'), False)


def test_missing_session_stops_lifetime_nav_and_starts_new_local_segment():
    dates = pd.to_datetime(['2014-10-17', '2014-10-20', '2014-10-21', '2014-10-22'])
    daily = pd.DataFrame({
        'index_code': '000852', 'model': 'dated_bands', 'trade_date': dates,
        'price_return': [.01, .02, .03, .04], 'total_return': [.01, .02, .03, .04],
        'missing_weight': [0, 0, .001, 0], 'unclassified_action_weight': 0,
    })
    official = daily[['index_code', 'trade_date']].assign(
        official_price_return=.08, official_total_return=.08,
        official_price_nav=[100, 108, 117, 126], official_total_nav=[100, 108, 117, 126],
    )
    result = compare(daily, official)
    np.testing.assert_allclose(result['total_nav'], [100, 102, np.nan, np.nan])
    np.testing.assert_allclose(result['total_segment_nav'], [np.nan, 102, np.nan, 104])
    np.testing.assert_allclose(result['total_plot_nav'], [np.nan, 102, np.nan, 117 * 1.04])


def test_temporary_replacement_charges_exit_loss_and_preserves_other_units():
    days = pd.date_range('2020-08-13', periods=3)
    market = pd.DataFrame([(day, symbol) for day in days for symbol in ('a', 'b', 'c')],
                          columns=['trade_date', 'security_id'])
    market = market.assign(instrument_id=market['security_id'], mark=10., quote=10., pre_close=10.,
                           observed_trade=True, return_reference_consistent=True, trade_status=1,
                           cash=0., bonus=0., rights=0., rights_proceeds=0.)
    market.loc[market['security_id'].eq('c') & market['trade_date'].eq(days[2]), 'quote'] = 11.
    reviews = pd.DataFrame({'index_code': '000852', 'effective_date': days[1], 'weight_reference_date': days[0],
                            'security_id': ['a', 'b'], 'start_shares': 1.})
    event = SimpleNamespace(outgoing='a', incoming='c', reference_price=10., start_shares=2., terminal_price=0.)
    result, holdings = calculate(market, reviews, days, days[0], days[-1], audit_dates=[days[-1]],
                                 replacements={('000852', days[-1]): [event]})
    np.testing.assert_allclose(result['total_return'], [0., .5 * (32 / 30) - 1])
    np.testing.assert_allclose(holdings.set_index('instrument_id').loc[['b', 'c'], 'replica_weight'], [10 / 32, 22 / 32])


def test_midcap_temporary_promotion_preserves_index_union_and_disjoint_smallcap():
    previous = {index: pd.Index(ids) for index, ids in {
        '000300': ['large'], '000905': ['warning'], '000906': ['large', 'warning'], '000852': ['promoted']}.items()}
    reserves = {'000905': pd.Index(['promoted']), '000852': pd.Index(['promoted', 'small'])}
    marks = pd.DataFrame({'observed_trade': True, 'is_st': 0, 'mark': 12.,
                          'circulating_shares': 40., 'total_shares': 100.}, index=['promoted', 'small'])
    events = pd.DataFrame({'index_code': ['000905'], 'instrument_id': ['warning'], 'source': ['notice'],
                           'terminal_price': [np.nan]})
    moves = temporary_replacements(events, previous, reserves, marks, pd.Timestamp('2026-01-12'))
    assert [(row['index_code'], row['incoming']) for row in moves] == [
        ('000905', 'promoted'), ('000906', 'promoted'), ('000852', 'small')]
    assert previous['000906'].equals(previous['000300'].union(previous['000905']))
    assert previous['000906'].intersection(previous['000852']).empty


def test_a50_respects_sector_coverage_and_requires_dated_inputs():
    ids = [f'stock-{i}' for i in range(60)]
    ranking = pd.DataFrame({'instrument_id': ids, 'avg_amount': 1, 'avg_float_size': np.arange(60, 0, -1)},
                           index=ids)
    screening = pd.DataFrame({'sector_l2': 'A', 'sector_l3': ids, 'esg_eligible': True,
                              'connect_eligible': True}, index=ids)
    screening.loc[ids[52], 'sector_l2'] = 'B'
    chosen = a50_members(ranking, screening)
    assert len(chosen) == 50 and ids[52] in chosen and ids[49] not in chosen
    with pytest.raises(ValueError, match='dated CSI industry'):
        a50_members(ranking, screening.drop(ids[52]))
