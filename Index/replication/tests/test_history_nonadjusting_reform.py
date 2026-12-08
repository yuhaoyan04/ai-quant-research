import pytest
from index_build.history_nonadjusting_reform import cash_then_nonadjusting_reform

CASH='''股票代码000667
名流置业集团股份有限公司2005年中期分红派息公告
一、分红派息方案向全体股东每10股派发现金股利人民币3.70元(含税)，公司本次不进行公积金转增股本。
二、股权登记日与除息日股权登记日为2006年1月16日，除息日为2006年1月17日。'''
REFORM='''股票代码000667
名流置业集团股份有限公司股权分置改革方案实施公告
公司股票将于2006年2月20日复牌，当日公司股票不计算除权参考价。
以资本公积金向方案实施股份变更登记日登记在册的全体流通股股东每10股转增1.37股，
以盈余公积金向方案实施股份变更登记日登记在册的全体流通股股东每10股转增2.50股，
合计向全体流通股股东每10股转增3.87股。'''


def test_cash_before_resumption_and_holder_shares_do_not_become_one_pricing_event():
    r=cash_then_nonadjusting_reform(CASH,REFORM,'sz.000667')
    assert r['cash_per_original_share']=='0.37'
    assert r['cash_ex_date']=='2006-01-17' and r['nonadjusting_reform_resumption_date']=='2006-02-20'
    assert r['actual_public_holder_bonus_per_share']=='0.387'
    assert r['no_adjustment_does_not_mean_zero_holder_shares'] and not r['physical_holder_settlement_proved']


@pytest.mark.parametrize('cash,reform',[
    (CASH,REFORM.replace('不计算除权参考价','不设涨跌幅限制')),
    (CASH,REFORM.replace('名流置业','其他公司')),
    (CASH,REFORM.replace('000667','000668')),
    (CASH,REFORM.replace('3.87股','3.88股')),
    (CASH,REFORM.replace('2006年2月20日','2006年1月17日')),
    (CASH.replace('向全体股东','向控股股东'),REFORM),
    (CASH.replace('不进行公积金转增股本','进行送股'),REFORM),
    (CASH.replace('2006年1月16日','2006年1月18日'),REFORM),
])
def test_reform_no_limit_is_not_no_adjustment_and_plans_must_have_identical_holder_identity(cash,reform):
    with pytest.raises(ValueError):cash_then_nonadjusting_reform(cash,reform,'sz.000667')
