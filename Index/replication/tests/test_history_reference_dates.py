from index_build.history_reference_dates import explicit_quote_reference_dates,reference_dates_in_window
from index_build.history_primary_levels import explicit_reference_levels


def test_resumption_and_ex_dates_are_distinct_listing_does_not_supply_trading_day():
    text='除权日：2024年11月18日。公司股票将于2024年12月13日开市起复牌。新增股份上市日：2024年11月19日。'
    rows=explicit_quote_reference_dates(text)
    assert {(r['date_role'],r['date']) for r in rows}=={('ex_date','2024-11-18'),('stock_resumption','2024-12-13')}
    assert all(r['unconditional_explicit_date'] for r in rows)


def test_invalid_dates_and_conditional_resumption_cannot_prove_a_schedule():
    assert not explicit_quote_reference_dates('公司股票将于2024年13月1日开市起复牌。')
    rows=explicit_quote_reference_dates('若获批准，公司股票将于2024年12月13日开市起复牌。')
    assert len(rows)==1 and not rows[0]['unconditional_explicit_date']


def test_exact_dated_actual_adjustment_is_not_a_hypothetical_threshold():
    text='如果登记日收盘价高于平均价，调整参考价；否则不调整。故公司股权登记日次一交易日（2022年12月20日）的股票开盘股价应当依据公司本次调整后的除权参考价格的计算公式进行除权调整，调整为2.64元/股。'
    rows=explicit_reference_levels(text)
    assert len(rows)==1 and rows[0]['source_explicit_effective_date']=='2022-12-20' and rows[0]['unconditional_scalar_statement']
    assert explicit_reference_levels('根据调整后的公式，本次除权后，公司股票参考价格为2.85元/股。')[0]['printed_reference']=='2.85'


def test_joint_field_and_named_exchange_resumption_are_explicit_not_listing_inferences():
    t='公司股票复牌及新增可流通股票上市日：2006年7月28日。公司股票将于2011年10月11日在上海证券交易所恢复上市。除权除息日及上市日为2021年12月31日。'
    rows=explicit_quote_reference_dates(t)
    assert {(r['date_role'],r['date']) for r in rows}=={('stock_resumption','2006-07-28'),('stock_resumption','2011-10-11'),('ex_date','2021-12-31')}


def test_halt_window_can_contain_ex_day_before_resumption_but_not_other_periods_or_unproved_dates():
    rows=explicit_quote_reference_dates('除权日：2024年11月18日。公司股票将于2024年12月13日开市起复牌。')
    assert reference_dates_in_window(rows,'2024-11-15','2024-12-13')=={'2024-11-18','2024-12-13'}
    assert not reference_dates_in_window(rows,'2024-11-15','2024-12-13','2024-11-14')
    assert not reference_dates_in_window(rows,'2024-12-16','2024-12-17')
def test_explicit_approved_resumption_and_first_trading_session_are_not_share_listing_dates():
    from index_build.history_reference_dates import explicit_quote_reference_dates
    text='公司A股股票获准于2012年6月15日起在深圳证券交易所恢复上市交易。公司恢复上市的首个交易日为2012年6月15日。'
    dates=explicit_quote_reference_dates(text)
    assert {r['date'] for r in dates if r['unconditional_explicit_date']}=={'2012-06-15'}
    assert all(r['date_role']=='stock_resumption' for r in dates)


def test_an_explicit_earlier_price_date_cannot_borrow_a_later_resumption_date():
    from index_build.history_reference_dates import explicit_quote_reference_dates,reference_dates_in_window
    rows=explicit_quote_reference_dates('公司股票于2014年6月27日作除权处理。公司股票自2014年9月30日起复牌。')
    assert reference_dates_in_window(rows,'2013-07-17','2014-09-30','2014-06-27')=={'2014-06-27'}
    assert not reference_dates_in_window(rows,'2013-07-17','2014-09-30','2014-06-26')
    rows=explicit_quote_reference_dates('公司股票（证券简称：示例，证券代码：002015）将于2016年1月11日（星期一）开市起复牌。')
    assert {r['date'] for r in rows}=={'2016-01-11'}
