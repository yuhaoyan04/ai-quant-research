import numpy as np
import pandas as pd
import pytest

from index_build.fixed_window import delist_events, maintain_samples, st_events
from index_build.security_audit import check_identities
from index_build.valuation_repair import repair_bounds


def test_registered_code_change_has_one_identity_with_dated_codes():
    changes = pd.DataFrame({
        'prior_instrument_id': ['sz.300114'], 'new_instrument_id': ['sz.302132'],
        'effective_date': pd.to_datetime(['2025-02-17']),
    })
    bars = pd.DataFrame({
        'instrument_id': ['sz.300114', 'sz.302132'], 'security_id': 'sz.300114',
        'trade_date': pd.to_datetime(['2025-02-14', '2025-02-17']),
    })
    check_identities(bars, changes)
    with pytest.raises(ValueError, match='outside the announced period'):
        check_identities(bars.iloc[[0]].assign(trade_date=pd.Timestamp('2025-02-17')), changes)


def test_st_exit_uses_known_state_at_the_monthly_session():
    sessions = pd.bdate_range('2025-12-01', '2026-02-27')
    panel = pd.DataFrame({
        'security_id': ['continued', 'removed', 'continued', 'removed', 'removed'],
        'trade_date': pd.to_datetime(['2025-12-10', '2025-12-10', '2025-12-16', '2025-12-16', '2026-01-08']),
        'available_date': pd.to_datetime(['2025-12-11', '2025-12-11', '2025-12-17', '2025-12-17', '2026-01-09']),
        'is_st': [0, 0, 1, 1, 0],
    })
    actual = st_events(panel, sessions)
    assert actual['instrument_id'].tolist() == ['continued']
    assert actual['effective_date'].tolist() == [pd.Timestamp('2026-01-12')]


def test_delisting_registry_rejects_dates_with_later_local_trades(tmp_path):
    path = tmp_path / 'delists.csv'
    path.write_text('instrument_id,delisting_date,source\nvalid,2026-01-17,exchange\nconflict,2026-01-16,exchange\n')
    panel = pd.DataFrame({'instrument_id': ['valid', 'conflict'], 'observed_trade': True,
                          'trade_date': pd.to_datetime(['2026-01-16', '2026-01-19'])})
    records, rejected = delist_events(path, panel, pd.bdate_range('2026-01-01', '2026-01-28'),
                                      pd.DataFrame({'prior_instrument_id': []}))
    assert records['effective_date'].iat[0] == pd.Timestamp('2026-01-19')
    assert rejected['instrument_id'].tolist() == ['conflict']


def test_market_wide_exit_keeps_all_baskets_and_only_assesses_outgoing_stock():
    previous = {code: pd.Index(rows) for code, rows in {
        '000300': ['a'], '000905': ['b'], '000906': ['a', 'b'], '000852': ['c']}.items()}
    reserves = {code: pd.Index(rows) for code, rows in {
        '000300': ['b'], '000905': ['c'], '000852': ['d']}.items()}
    reference = pd.DataFrame({'mark': 1., 'observed_trade': True, 'is_st': 0,
                              'circulating_shares': 40., 'total_shares': 100.}, index=['b', 'c', 'd'])
    events = pd.DataFrame({'instrument_id': ['a'], 'source': ['notice'], 'event_type': ['delist'],
                           'terminal_price': [.00001]})
    moves = pd.DataFrame(maintain_samples(events, previous, reserves, reference, pd.Timestamp('2024-01-12')))
    assert previous['000906'].equals(previous['000300'].union(previous['000905']))
    assert previous['000906'].intersection(previous['000852']).empty
    assert set(moves.loc[moves['terminal_price'].notna(), 'index_code']) == {'000300', '000906'}
    assert np.isclose(moves.loc[moves['index_code'].eq('000906'), 'terminal_price'].iat[0], .00001)


def test_quote_repair_restarts_at_prior_review_and_reaches_next_review():
    dates = pd.Series(pd.to_datetime(['2013-12-16', '2014-06-16', '2014-12-15']))
    gaps = pd.DataFrame({'instrument_id': ['confirmed', 'other'], 'missing_quote_or_reference': True,
                         'trade_date': pd.to_datetime(['2014-04-03', '2014-07-14'])})
    repairs = pd.DataFrame({'instrument_id': ['confirmed'],
                            'trade_date': pd.to_datetime(['2014-04-03'])})
    assert repair_bounds(dates, gaps, repairs) == (dates[0], dates[1])
