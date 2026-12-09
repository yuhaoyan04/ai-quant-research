from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from overlay_reform_seven_issuer_terms import parse_direct, prior_only


BODY='600697 股权登记日为2006年10月25日。对价股份上市日：2006年10月27日。流通股股东每10股获付1股公司股份；流通股股东每持有10股将获得2股定向转增股份；相当于1.727股的对价'
PRIOR='000620 股份变更登记日为2011年6月1日。对价股份到账日为2011年6月2日。流通股股东每10股可获得4股；非流通股股东共需支付股份总数为60,192,000股；公司股票仍处于暂停上市状态'
RESUME='000620 2011年7月8日起在深圳证券交易所恢复上市交易，前收盘价为最近一次增发价，即2.27元/股'


def test_stock_legs_and_prior_action_are_typed():
    value,legs=parse_direct('18530805',BODY)
    assert value=='3' and len(legs)==2
    info=prior_only(PRIOR,RESUME)
    assert info['target_day_allocation_inferred'] is False
    assert info['issuer_scheduled_credit_date']=='2011-06-02'


@pytest.mark.parametrize('frm,to',[('获付1股','获付1.727股'),('2股定向转增','0.727股定向转增'),('600697','600385'),
    ('2006年10月25日','2006年10月27日'),('上市日','账户到账日'),('相当于1.727股','相当于3股')])
def test_separate_stock_and_equivalent_fields(frm,to):
    with pytest.raises(ValueError):parse_direct('18530805',BODY.replace(frm,to))


@pytest.mark.parametrize('frm,to',[('2011年6月2日','2011年7月8日'),('60,192,000','60,190,000'),('暂停上市','恢复上市')])
def test_june_delivery_cannot_become_july_allocation(frm,to):
    with pytest.raises(ValueError):prior_only(PRIOR.replace(frm,to),RESUME)
