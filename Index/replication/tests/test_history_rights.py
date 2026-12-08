from decimal import Decimal
import pytest
from index_build.history_rights import rights_issue_source_evidence,rights_only_quoted_reference,historical_actual_rights_result


def test_offered_rights_are_separate_from_realized_reference_ratio():
    s='原股东按照每10股配售4股的比例配售，发行价格为3.36元/股。'
    s+='除权价格依据实际配股比例计算，实际配股比例相当于每10股配售3.722702股。'
    e=rights_issue_source_evidence(s)
    assert e['offered_holder_ratios']==['0.4'] and e['actual_reference_ratios']==['0.3722702']
    assert e['subscription_prices']==['3.36'] and not e['full_physical_account_admission']
    assert not rights_issue_source_evidence('每10股配售4股。')['actual_reference_ratios']
    assert rights_only_quoted_reference('5.23','3.36','0.3722702').quantize(Decimal('.01'))==Decimal('4.72')


def test_listing_forecast_and_credit_are_not_actual_delivery():
    e=rights_issue_source_evidence('股权登记日2026年8月12日。'
        '本公告披露当日（2026年8月21日，R+7日）即为发行成功的除权基准日。'
        '本次配股新增股份预计于2026年9月2日上市。')
    assert e['registration_dates']==['2026-08-12'] and e['ex_dates']==['2026-08-21']
    assert e['expected_listing_dates']==['2026-09-02'] and e['listing_is_expected_not_confirmed']
    assert not e['actual_share_credit_date_certified']
    for values in [('0','3','.4'),('5','nan','.4'),('5','3','-1')]:
        with pytest.raises(ValueError):rights_only_quoted_reference(*values)


def actual_result():
    return ('配股发行结果公告。向全体A股股东按照每10股配3股的比例配售，发行价格为3元/股。'
        '二、发行结果公司无限售条件股股东持股总量为400股，公司有限售条件股股东持股总量为600股。'
        '本次配股认购配股数量合计为200股。三、本公告见报当日即为发行成功的除权基准日，'
        '除权价格依据实际配股比例计算。2007年10月18日')


def test_actual_issued_A_shares_use_two_disjoint_A_holder_classes_not_AH_capital():
    text=actual_result().replace('二、发行结果','A、H总股本5000股。二、发行结果')
    result=historical_actual_rights_result(text,'2007-10-18')
    assert result['before_A_shares']=='1000' and result['actual_reference_ratio']=='0.2'
    assert result['offered_holder_ratio']=='0.3' and result['holder_subscription_not_inferred']
    assert result['cash_dividend_not_inferred'] and not result['full_physical_account_admission']


@pytest.mark.parametrize('old,new',[
    ('公司有限售条件股股东持股总量为600股','A、H总股本600股'),
    ('本次配股认购配股数量合计为200股','控股股东认购数量为200股'),
    ('合计为200股','合计为400股'),
    ('除权价格依据实际配股比例计算','除权价格待确定'),
    ('2007年10月18日','2007年10月19日'),
    ('全体A股股东','全体H股股东'),
])
def test_missing_A_basis_nominal_or_large_holder_take_up_and_undated_result_are_not_certificates(old,new):
    with pytest.raises(ValueError):historical_actual_rights_result(actual_result().replace(old,new),'2007-10-18')
