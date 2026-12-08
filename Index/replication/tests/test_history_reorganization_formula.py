import pytest
from index_build.history_reorganization_formula import FORMULA,typed_reorganization_pricing_terms,reconcile_pricing_terms,evaluate_reorganization_reference
from index_build.history_reorganization_formula import bind_supplementary_pricing_source


def source():
    return (FORMULA+'。由于不涉及现金红利、股票红利及配股。'
        '原流通股份数为本次转增前公司原股东持有的A股流通股100股。转增股份抵偿的债务为20元。'
        '转增股份抵偿债务导致流通股份变动数为10股。重整投资人整体受让转增股份导入的金额为10元。'
        '代偿原控股股东占款的金额为5元。重整投资人受让转增股份导致流通股份变动数为10股。'
        '转增的股票向原股东分配，导致对流通股份变动数为5股。'
        '如上述公式计算结果大于公司本次除权除息日前股票收盘价，调整后公司参考价格与公司本次股票收盘价格一致。'
        '如上述公式计算结果小于公司本次除权除息日前股票收盘价，则公司股价根据上述公式进行除权调整。')


def test_literal_affine_equation_and_both_branches_not_a_free_stock_bonus():
    packet=typed_reorganization_pricing_terms(source());terms=reconcile_pricing_terms([packet])
    assert str(evaluate_reorganization_reference(5,terms))=='4.20'
    assert str(evaluate_reorganization_reference(.5,terms))=='0.50'
    assert packet['share_figures_are_pricing_inputs_not_owned_share_ratios']


@pytest.mark.parametrize('mutation',[
    lambda s:s.replace('原流通股份数为本次转增前公司原股东持有的A股流通股100股','公司总股本100股'),
    lambda s:s.replace('由于不涉及现金红利、股票红利及配股','现金方案待核'),
    lambda s:s.replace('债务为20元','债务为20万元'),
    lambda s:s.replace('如上述公式计算结果大于','如果待确认公式结果大于'),
    lambda s:s.replace('转增股份抵偿债务的金额','另一种金额'),
])
def test_company_total_missing_zero_wrong_units_or_unproved_formula_are_not_substitutes(mutation):
    packet=typed_reorganization_pricing_terms(mutation(source()))
    with pytest.raises(ValueError):reconcile_pricing_terms([packet])


def test_conflicting_typed_terms_are_not_selected_for_a_better_price_fit():
    good=typed_reorganization_pricing_terms(source())
    other=typed_reorganization_pricing_terms(source().replace('债务为20元','债务为21元'))
    with pytest.raises(ValueError):reconcile_pricing_terms([good,other])
    with pytest.raises(ValueError):typed_reorganization_pricing_terms(source()+'转增股份抵偿的债务为21元。')


def identity_sources():
    primary='证券代码：600000 编号：临2021-105\n示例药业股份有限公司\n关于重整计划实施的公告\n'+source()
    support='甲证券股份有限公司关于示例药业股份有限公司的专项意见\n《示例药业股份有限公司关于重整计划实施的公告》（公告编号:临2021-105）\n'+source()
    return primary,support


def test_supplement_requires_full_legal_identity_exact_notice_and_all_shared_plan_figures():
    primary,support=identity_sources();result=bind_supplementary_pricing_source(primary,support,'sh.600000')
    assert result['issuer_legal_name']=='示例药业股份有限公司' and len(result['shared_typed_plan_fields'])==6


@pytest.mark.parametrize('mutation',[
    lambda s:s.replace('示例药业股份有限公司','示例药业集团'),
    lambda s:s.replace('临2021-105','临2021-106'),
    lambda s:s.replace('关于重整计划实施的公告','关于另一个方案的公告'),
    lambda s:s.replace('债务为20元','债务为21元'),
])
def test_lookalike_name_wrong_notice_or_other_plan_cannot_supply_missing_fields(mutation):
    primary,support=identity_sources()
    with pytest.raises(ValueError):bind_supplementary_pricing_source(primary,mutation(support),'sh.600000')
