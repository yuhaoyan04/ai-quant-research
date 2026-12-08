from decimal import Decimal
import pytest
from index_build.history_virtual_distribution import virtual_distribution_source_pair


ISSUER='''证券代码600738
兰州民百(集团)股份有限公司2019年第三季度权益分派实施公告
二、分配方案
公司以实施利润分配方案时股权登记日的总股本773464476股，扣除股份回购专户中的股份数量22472240股，
实际应分配股数为750992236股。利润分配总额人民币227044750.80元不变。
向全体股东预计每10股派发现金红利3.0233元(含税)。本次利润分配不送股、不进行资本公积金转增股本。
三、相关日期'''
SUPPORT='''关于兰州民百(集团)股份有限公司差异化分红事项
致：兰州民百(集团)股份有限公司
2019年第三季度分配。
公司目前总股本773464476股，本次参与分配的股数为750992236股，
公司回购专户中的股份22472240股不参与本次分配。
实际利润分配总额人民币227044750.80元，预计每10股派发现金红利3.0233元(含税)。
本次利润分配方案不涉及送转股，因此流通股股份变动比例为“0”。
虚拟分派的现金红利=227044750.80÷773464476=0.29354。
实际分派的现金红利=227044750.80÷750992236=0.30233。'''


def test_exact_entity_and_five_typed_plan_fields_bind_virtual_pricing_not_actual_dividend():
    result=virtual_distribution_source_pair(ISSUER,SUPPORT,'sh.600738','cash_only_with_total_cash_reference')
    terms=result['pricing_alternatives']
    assert len(terms)==2 and terms[0]['cash']=='0.29354'
    assert Decimal(terms[1]['cash'])==Decimal('227044750.8')/Decimal('773464476')
    assert all(v['bonus']=='0' for v in terms)
    assert result['typed_shared_plan_values']['actual_holder_cash']=='0.30233'
    assert result['professional_application_is_not_exchange_approval']


@pytest.mark.parametrize('issuer,support',[
    (ISSUER,SUPPORT.replace('兰州民百','北京民百')),
    (ISSUER,SUPPORT.replace('773464476股','773464477股')),
    (ISSUER,SUPPORT.replace('750992236股','750992237股')),
    (ISSUER,SUPPORT.replace('3.0233元','3.0234元')),
    (ISSUER,SUPPORT.replace('=0.29354','=0.30233')),
    (ISSUER,SUPPORT.replace('变动比例为“0”','变动比例未定')),
    (ISSUER.replace('不送股、不进行','每股送1股、不进行'),SUPPORT),
    (ISSUER,SUPPORT.replace('2019年第三季度','2018年第三季度')),
])
def test_no_fuzzy_identity_wrong_share_basis_or_silent_zero_stock_leg(issuer,support):
    with pytest.raises(ValueError):virtual_distribution_source_pair(issuer,support,'sh.600738','cash_only_with_total_cash_reference')


STOCK_ISSUER='''证券代码600681
百川能源股份有限公司2018年年度权益分派实施公告
应分配股数1028066293股，比2018年报告期末总股本减少3447500股。
每股派发现金红利0.5元人民币(含税)，每股转增0.4股，
共计派发现金红利514033146.50元，共计转增股份411226517股，本次分配后总股本为1442740310股。'''
STOCK_SUPPORT='''关于百川能源股份有限公司差异化分红事项
致：百川能源股份有限公司
2018年度分配：应分配股数1028066293股，总股本1031513793股为基数，减少3447500股即公司已经回购。
每10股派发现金红利人民币5.00元(含税)，每股转增0.4股，共计派发现金红利514033146.50元，
共计转增股份411226517股，公司总股本为1442740310股。
虚拟分派的现金红利=应分配股本数*每股分红金额/总股本=1028066293*0.5/1031513793≈0.4983≈0.49
虚拟分派的流通股份变动比例=应分配股本数*每股转增股数/总股本=1028066293*0.4/1031513793≈0.3987≈0.39
根据虚拟分派计算的除权(息)参考价格=[(前收盘价-现金红利)+配股款]÷(1+流通股变动比例)=[(13.16-0.49)+0×0.39]÷(1+0.39)。'''


def test_terminal_source_pricing_assignments_are_kept_separate_from_intermediate_and_actual_terms():
    result=virtual_distribution_source_pair(STOCK_ISSUER,STOCK_SUPPORT,'sh.600681','declared_terminal_virtual_cash_and_stock')
    assert result['pricing_alternatives']==[{'cash':'0.49','bonus':'0.39'}]
    assert result['typed_shared_plan_values']['actual_holder_cash']=='0.5'
    assert result['typed_shared_plan_values']['actual_holder_stock']=='0.4'
    for bad in [STOCK_SUPPORT.replace('≈0.4983≈0.49','≈0.4983≈0.48'),
                STOCK_SUPPORT.replace('≈0.3987≈0.39','≈0.3887≈0.39'),
                STOCK_SUPPORT.replace('现金红利人民币5.00','现金红利人民币4.90'),
                STOCK_SUPPORT.replace('[(13.16-0.49)','[(13.16-0.50)')]:
        with pytest.raises(ValueError):virtual_distribution_source_pair(STOCK_ISSUER,bad,'sh.600681','declared_terminal_virtual_cash_and_stock')
