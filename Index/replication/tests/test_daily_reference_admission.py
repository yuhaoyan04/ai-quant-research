import pytest

from index_build.official_daily_reference import validate_archive_row, validate_archive_prices


def target():
    return dict(instrument_id='sz.000616', previous_actual_date='2007-11-09', trade_date='2007-11-14',
        official_archive_url='https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1815_stock&TABKEY=tab1&txtDMorJC=000616&txtBeginDate=2007-11-14&txtEndDate=2007-11-14',
        official_report_catalog_id='1815_stock', official_archive_sha256='c'*64, official_source_page_sha256='a'*64,
        quote_sha256='d'*64, target_ohlc_matches_official_and_independent=True, previous_actual_bar_preserved=True,
        original_quoted_value_unchanged=True, holder_share_ratio_must_not_be_inferred_from_reference=True,
        previous_quote_certified_by_official_archive=False, physical_entitlement_certified=False,
        formal_trading_admission=False, contemporaneous_download_receipt_proved=False,
        official_predecessor_comparison='CONFLICT_PRESERVED', prior_source_conflict=True,
        validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information',
        official_close=20.65, official_pre_close=20.31, old_pre_close=20.31, new_pre_close=20.31,
        official_pct_chg=1.67, old_pct_chg=1.674053, new_pct_chg=1.674053)


@pytest.mark.parametrize('change', [
    {'trade_date':'2007-11-13'}, {'quote_sha256':''}, {'instrument_id':'sz.000610'},
    {'prior_source_conflict':False}, {'previous_quote_certified_by_official_archive':True},
    {'formal_trading_admission':True}, {'old_pre_close':20.41}, {'official_pct_chg':1.68},
])
def test_target_daily_quote_scope_and_original_fields(change):
    row = target()
    validate_archive_row(row)
    validate_archive_prices(row)
    with pytest.raises(ValueError):
        validate_archive_row(row | change)
        validate_archive_prices(row | change)
