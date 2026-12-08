import pytest
from index_build.history_entitlements import shareholder_total_return,floating_reform_share_terms,original_holder_stock_exclusions


def test_ex_date_cash_and_stock_wealth_are_not_inferred_from_opening_gaps_or_market_reference():
    assert shareholder_total_return(10.,9.8,cash=.2)==pytest.approx(0.)
    assert shareholder_total_return(10.,5.,bonus=1.)==pytest.approx(0.)
    # A reorganization's new capital belongs to its creditors, not the old holder.
    assert shareholder_total_return(10.,2.)==pytest.approx(-.8)
    assert shareholder_total_return(10.,12.)==pytest.approx(.2)


def test_literal_received_shares_exclude_counterfactual_equivalences_and_capital_totals():
    t='流通股股东每持有10股流通股将获得由公司资本公积金定向转增的6.6股股份，相当于流通股股东每10股流通股获送2.02股的对价。'
    result=floating_reform_share_terms(t)
    assert result['unambiguous_bonus']==.66 and not result['ambiguity']
    assert floating_reform_share_terms('总股本由100股增加至150股。')['unambiguous_bonus'] is None


def test_conflicting_holder_ratios_remain_ambiguous():
    r=floating_reform_share_terms('流通股股东每10股转增3股。流通A股股东每10股转增4股。')
    assert r['ambiguity'] and r['unambiguous_bonus'] is None
    assert original_holder_stock_exclusions('本次转增的股票不向原股东分配，全部用于偿还债务。')[0]['bonus_to_original_holder']==0
    assert original_holder_stock_exclusions('前述转增股票不向原股东进行分配，全部由投资人受让。')[0]['bonus_to_original_holder']==0
    assert original_holder_stock_exclusions('前述转增形成的1,794,775,108股股票不向原股东分配。')[0]['bonus_to_original_holder']==0
    assert not original_holder_stock_exclusions('如果方案获批，本次转增股票不向原股东进行分配。')
    assert not original_holder_stock_exclusions('本次并非转增股票不向原股东进行分配。')
    assert original_holder_stock_exclusions('本次转增股票不向原出资人分配。')[0]['bonus_to_original_holder']==0
    assert original_holder_stock_exclusions('向原股东分配导致流通股份增加数为0股。')[0]['bonus_to_original_holder']==0
    assert not original_holder_stock_exclusions('若计划调整，向原股东分配导致股份增加数为0股。')


def test_original_share_delivery_label_with_gupiao_is_not_a_missing_effective_date():
    from index_build.history_action_terms import implementation_dates
    t='公司股票复牌及新增可流通股票上市日：2006年7月28日。'
    assert implementation_dates(t)=={'2006-07-28'}


def test_current_summary_sums_parallel_owned_shares_and_excludes_equivalence_and_old_plan():
    from index_build.history_entitlements import current_reform_summary
    t='股权分置改革实施公告。重要提示：股权分置改革的方案为流通股股东每10股获得3.1股转增股份、每10股获得0.7股送股。复牌日：2006年12月6日。一、历史情况全体股东每10股转增2股。'
    assert current_reform_summary(t)['actual_bonus']==pytest.approx(.38)
    t='股权分置改革实施公告。重要提示：股权分置改革的方案为流通股股东每持有10股获得1股股份，同时获得4股转增股份，相当于流通股股东每10股获得2.5股。复牌日：2007年2月26日。'
    assert current_reform_summary(t)['actual_bonus']==pytest.approx(.5)
    assert current_reform_summary(t.replace('方案为','调整前原方案为')) is None


def test_summary_keeps_both_consideration_and_directed_reserve_shares():
    from index_build.history_entitlements import current_reform_summary
    t='股权分置改革实施公告。重要提示：股权分置改革方案为流通股股东每10股获得非流通股股东支付的1.5股股份对价和资本公积金定向转增6股股份。复牌日：2006年8月10日。'
    assert current_reform_summary(t)['actual_bonus']==pytest.approx(.75)
    assert current_reform_summary(t.replace('和资本公积金定向转增','和其他未说明的权利')) is None


def test_explicit_current_total_requires_the_two_components_to_add_up():
    from index_build.history_entitlements import current_reform_summary
    t=('股权分置改革实施公告。重要内容提示：本公司股权分置改革方案为：'
       '以现有流通股为基数向方案实施股权登记日登记在册的全体流通股股东转增，流通股股东每持有10股流通股将获得3股的转增股份。'
       '非流通股股东向全体流通股股东每10股送出0.6股股份。'
       '本方案实施完毕后，以流通股股东持有的股份为基础，流通股股东每10股增加3.6股，相当于流通股股东每10股获得1.85股。复牌日：2006年8月10日。')
    assert current_reform_summary(t)['actual_bonus']==pytest.approx(.36)
    assert current_reform_summary(t.replace('增加3.6','增加3.8')) is None


def test_separate_current_plan_paragraphs_require_distinct_component_roles():
    from index_build.history_entitlements import current_reform_summary
    t=('股权分置改革方案实施公告。重要提示：1、股权分置改革方案为：'
       '（1）非流通股东回购部分资产。'
       '（2）流通股股东每10股获得集团支付的1股股份。'
       '（3）以资本公积金向流通股股东每10股定向转增1.8股。'
       '2、股权分置改革方案实施股权登记日为2006年5月10日。'
       '其他历史流通股股东每10股转增9股。')
    assert current_reform_summary(t)['actual_bonus']==pytest.approx(.28)
    assert current_reform_summary(t.replace('获得集团支付的1股','定向转增1股')) is None
    assert current_reform_summary(t.replace('（3）','方案二或者（3）')) is None
