import pytest
from index_build.history_distributions import distribution_terms,compose_distribution_fields


def record(**overrides):
    return dict(dividOperateDate='2024-05-08',dividRegistDate='2024-05-07',dividPayDate='2024-05-10',
        dividStockMarketDate='2024-05-09',dividCashPsBeforeTax='0.2',dividStocksPs='0',dividReserveToStockPs='0.5',**overrides)


def test_actual_cash_and_share_dates_remain_distinct_from_reference_price():
    terms=distribution_terms(record());result=compose_distribution_fields(15.2,[terms])
    assert terms['complete_dated_fields'] and terms['cash_payment_date']=='2024-05-10'
    assert result['theoretical_reference']==10 and result['shares_per_initial_share']==1.5
    assert result['cash_receivable_per_initial_share']==.2 and not result['portfolio_return_computed']


def test_missing_terms_or_delivery_are_not_silently_zero_filled():
    r=record();r['dividCashPsBeforeTax']='';assert not distribution_terms(r)['complete_dated_fields']
    r=record();r['dividStockMarketDate']='';terms=distribution_terms(r)
    assert not terms['complete_dated_fields']
    with pytest.raises(ValueError):compose_distribution_fields(10,[terms])
    r=record();r['dividPayDate']='2024-05-06';assert not distribution_terms(r)['complete_dated_fields']


def test_ordinary_cash_only_record_does_not_require_a_share_listing_date():
    r=record();r.update(dividStockMarketDate='',dividReserveToStockPs='0')
    assert distribution_terms(r)['complete_dated_fields']


def test_closed_plan_can_prove_zero_stock_without_filling_arbitrary_blanks():
    from index_build.history_distributions import closed_per_ten_plan
    from decimal import Decimal
    p=closed_per_ten_plan('10派4.1元（含税，扣税后3.69或4.1元）')
    assert p['cash']==Decimal('.41') and p['stock']==0 and p['reserve']==0
    p=closed_per_ten_plan('10转2派1.5元(含税)')
    assert p['reserve']==Decimal('.2') and p['cash']==Decimal('.15')
    for value in ['', '派息待定', '10派4.1美元', '10派4.1元及其他股份安排', '10派1派2元','10派1股','10送1元']:
        assert closed_per_ten_plan(value) is None


def test_independent_full_plans_resolve_blanks_but_conflicts_fail_closed():
    from index_build.history_distributions import reconcile_distribution_observations as reconcile
    one=dict(source_kind='cninfo',plan='10派4.1元(含税)',cash='.41',stock=None,reserve=None,
        ex_date='2025-07-16',registration_date='2025-07-15',cash_payment_date='2025-07-16')
    two=dict(one,source_kind='eastmoney',plan='10派4.10元(含税,扣税后3.69元)')
    assert not reconcile([one])['complete_dated_fields']
    checked=reconcile([one,two]);assert checked['complete_dated_fields'] and checked['bonus_per_share']==0
    assert one['stock'] is None  # Immutable raw blank, not a zero-fill operation.
    assert not reconcile([one,dict(two,cash='.42')])['complete_dated_fields']
    assert not reconcile([one,two,dict(source_kind='baostock',cash='.42')])['complete_dated_fields']


def test_distinct_same_day_legs_need_independent_total_coverage_without_double_counting():
    from index_build.history_distributions import reconcile_distribution_observations as reconcile
    common=dict(ex_date='2026-04-22',registration_date='2026-04-21',cash_payment_date='2026-04-22')
    a=dict(common,source_kind='cninfo',leg_id='annual',plan='10派21.78元')
    b=dict(common,source_kind='cninfo',leg_id='special',plan='10派47.79元')
    third=dict(common,source_kind='eastmoney',plan='10派69.57元')
    assert reconcile([a,b,third])['cash_per_share']==6.957
    x=dict(common,source_kind='cninfo',leg_id='annual',plan='10派5元')
    y=dict(x,leg_id='quarterly');one=dict(common,source_kind='eastmoney',plan='10派5元')
    assert not reconcile([x,y,one,one])['complete_dated_fields']
    assert reconcile([x,y,dict(one,plan='10派10元')])['cash_per_share']==1
    assert not reconcile([x,dict(x,plan='10派6元'),one])['complete_dated_fields']


def test_credit_is_not_listing_and_two_source_dates_cannot_be_averaged():
    from index_build.history_distributions import reconcile_distribution_observations as reconcile
    one=dict(source_kind='cninfo',plan='10转2股',ex_date='2025-07-16',registration_date='2025-07-15',share_credit_date='2025-07-18')
    two=dict(one,source_kind='baostock')
    assert not reconcile([one,two])['complete_dated_fields']
    checked=reconcile([one,dict(two,share_listing_date='2025-07-17')])
    assert checked['complete_dated_fields'] and checked['share_tradable_not_before']=='2025-07-18'
    assert not reconcile([one,dict(two,registration_date='2025-07-14')])['complete_dated_fields']


def test_issuer_full_plan_excludes_tax_amount_and_does_not_infer_listing():
    from index_build.history_distributions import issuer_distribution_fields
    text='''一、权益分派方案 1、本公司年度权益分派方案为：以公司总股本为基数，向全体股东每10股派0.8元人民币现金。
      2、扣税说明：每10股补缴税款0.16元。二、权益登记日与除权除息日
      本次权益登记日为：2025年5月14日。除权除息日为：2025年5月15日。
      四、权益分派方法 代派的现金红利将于2025年5月15日通过证券公司划入资金账户。'''
    p=issuer_distribution_fields(text)
    assert p['cash']=='0.08' and p['stock']=='0' and p['ex_date']=='2025-05-15'
    assert p['share_listing_date'] is None
    for amount in ['1','10','4.10']:
        q=issuer_distribution_fields(text.replace('派0.8元',f'派{amount}元'))
        assert float(q['cash'])==float(amount)/10 and q['stock']=='0'
    assert issuer_distribution_fields(text.replace('向全体股东','向部分股东')) is None
    assert issuer_distribution_fields(text.replace('现金。','现金，其中部分股东不参加。')) is None
    partial=text.replace('每10股派0.8元人民币现金','每10股转增4股，每10本公司董事会保证真实\f股派10元人民币现金')
    assert issuer_distribution_fields(partial) is None
def test_actual_cash_clause_keeps_per_share_and_per_ten_units():
    from index_build.history_distributions import cash_per_share_from_explicit_clause as read
    from decimal import Decimal
    assert read('A股每股现金红利1.03元')==Decimal('1.03')
    assert read('每10股合并派发现金红利人民币3.5元')==Decimal('.35')
    assert read('中小股东每股派发现金红利0.4598元')==Decimal('.4598')
    assert read('每10股派1元，每10股派2元') is None
    assert read('虚拟每股现金红利0.41元') is None


