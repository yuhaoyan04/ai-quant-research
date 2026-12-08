import numpy as np
import pandas as pd
import pytest

from index_build.history_status import apply_historical_status, explicit_stock_dates
from index_build.history_repair import rebuild_reference_chain


def test_explicit_event_dates_ignore_estimates_and_other_issuers_dates():
    text = '本公司股票自2023 年3月1日起停牌，预计将于2023年3月15日前复牌。公司股票自2023年3月13日起复牌。'
    assert explicit_stock_dates(text, '停牌') == ['2023-03-01']
    assert explicit_stock_dates(text, '复牌') == ['2023-03-13']
    assert explicit_stock_dates('公司股票将于2023年12月1日（星期五）开市起复牌。', '复牌') == ['2023-12-01']


def fixture():
    dates = pd.bdate_range('2023-03-01', periods=3)
    f = pd.DataFrame(dict(security_id=['bj.920039']*2, instrument_id=['bj.920039']*2, exchange=['bj']*2,
        trade_date=dates[[0, 2]], available_date=dates[[1, 2]], session_id=[0, 2], is_st=[np.nan]*2,
        observed_trade=[True]*2, trade_status=[1]*2, close=[10., 11.], pre_close=[np.nan, 10.], pct_chg=[np.nan, 10.],
        canonical_security_day=[True]*2, action_evidence=['unconfirmed_break', 'ordinary']))
    h = pd.DataFrame([dict(security_id='bj.920039', instrument_id='bj.920039', trade_date=dates[1], evidence_verified=True, evidence_id='notice')])
    scope = dict(classification='retrospectively_reconstructed_normal', first_warning_effective='2025-05-06', start='2021-11-15', end_exclusive='2025-01-01')
    return f, dates, h, scope


def test_verified_halt_rows_never_fabricate_quotes_and_preserve_reported_status():
    f, dates, h, scope = fixture()
    out = apply_historical_status(f, dates, h, scope)
    assert out.reported_is_st.isna().all() and out.is_st.eq(0).all()
    middle = out.iloc[1]
    assert not middle.observed_trade and not middle.source_original_row and pd.isna(middle.close)
    linked = rebuild_reference_chain(out)
    assert linked.qfq_status.tolist() == ['segment_start', 'no_trade', 'linked']
    assert np.isnan(linked.qfq_return_1d.iloc[1]) and linked.qfq_return_1d.iloc[2] == pytest.approx(.1)


def test_unknown_halts_duplicate_keys_and_out_of_scope_reconstruction_are_rejected():
    f, dates, h, scope = fixture()
    h.loc[0, 'evidence_verified'] = False
    with pytest.raises(ValueError, match='Unproved'):
        apply_historical_status(f, dates, h, scope)
    h.loc[0, 'evidence_verified'] = True
    h.loc[0, 'trade_date'] = dates[0]
    with pytest.raises(ValueError, match='duplicates'):
        apply_historical_status(f, dates, h, scope)
    h.loc[0, 'trade_date'] = dates[1]
    scope['end_exclusive'] = '2026-01-01'
    with pytest.raises(ValueError, match='audited BSE history'):
        apply_historical_status(f, dates, h, scope)


def test_original_warning_and_other_exchange_unknowns_are_preserved():
    f, dates, h, scope = fixture()
    f.loc[0, 'is_st'] = 1
    out = apply_historical_status(f, dates, h.iloc[:0], scope)
    assert out.is_st.tolist() == [1, 0]
    assert out.reported_is_st.iloc[0] == 1
    f['exchange'] = 'sh'
    out = apply_historical_status(f, dates, h.iloc[:0], scope)
    assert pd.isna(out.is_st.iloc[1])


def test_reserved_prices_and_wrong_issuer_halt_rows_are_rejected():
    f, dates, h, scope = fixture()
    h.loc[0, 'instrument_id'] = 'bj.920090'
    with pytest.raises(ValueError, match='identity mismatch'):
        apply_historical_status(f, dates, h, scope)
    f.loc[1, 'trade_date'] = pd.Timestamp('2025-01-02')
    with pytest.raises(ValueError, match='Reserved'):
        apply_historical_status(f, dates, h.iloc[:0], scope)


def test_resumption_clause_inherits_stock_subject_but_forecasts_and_bonds_are_not_certificates():
    t='本公司股票自2025年4月30日起停牌，并于2025年5月6日（星期二）开市起复牌。'
    assert explicit_stock_dates(t,'复牌')==['2025-05-06']
    assert explicit_stock_dates('本公司股票将继续停牌，预计将于2025年6月10日前复牌。','复牌')==[]
    assert explicit_stock_dates('本公司股票继续停牌。债券于2025年6月10日复牌。','复牌')==[]
