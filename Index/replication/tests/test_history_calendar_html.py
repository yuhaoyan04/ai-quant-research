import pytest
from index_build.history_calendar_html import sina_dividend_calendar


def test_only_named_dividend_table_is_projected_and_blanks_stay_unknown():
    s='<title>公司(000157)</title><table><tr><td>其他数据123</td></tr></table>'
    s+='<table id="sharebonus_1"><tr><th>公告日期 分红方案(每10股) 送股 转增 派息(税前)(元) 红股上市日</th></tr>'
    s+='<tr><td>2006-03-01</td><td>0</td><td>--</td><td>2.5</td><td>实施</td><td>2006-03-03</td><td>2006-03-02</td><td>--</td><td><a>查看</a></td></tr></table>'
    r=sina_dividend_calendar(s,'000157')['records'][0]
    assert r['cash_per_ten']=='2.5' and r['reserve_per_ten'] is None and r['bonus_per_ten']=='0'
    assert r['stock_listing_date'] is None and 'cash_payment_date' not in r
    for bad in [s.replace('000157','000158'),s.replace('每10股','每股'),s.replace('派息(税前)','派息(税后)'),s.replace('<td>2.5</td>','<td>待定</td>')]:
        with pytest.raises(ValueError):sina_dividend_calendar(bad,'000157')


def test_unimplemented_rows_and_empty_calendar_are_not_zero_cash_proof():
    head='<title>公司(000157)</title><table id="sharebonus_1"><tr><th>公告日期 每10股 送股 转增 派息(税前) 红股上市日</th></tr>'
    s=head+'<tr><td>2006-03-01</td><td>0</td><td>0</td><td>2</td><td>预案</td><td>--</td><td>--</td><td>--</td><td>查看</td></tr></table>'
    e=sina_dividend_calendar(s,'000157')
    assert e['records']==[] and e['nonimplemented_rows_excluded']==1
    assert sina_dividend_calendar(head+'<tr><td>暂时没有数据！</td></tr></table>','000157')['empty_table_not_zero_distribution_proof']
