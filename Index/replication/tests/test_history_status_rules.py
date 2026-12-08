import pytest
from index_build.history_status_rules import rule_based_implementation_date
from index_build.history_status_rules import later_issuer_implementation_date


def fixture():
    rule = dict(exchange='sz', board='chinext',
        edition_heading='深圳证券交易所创业板股票上市规则(2023年8月修订)',
        clause='10.3.3', following_clause='10.3.4', risk_category='退市风险警示',
        required_rule_phrases=['公告后停牌一天', '自复牌之日起', '实施退市风险警示'],
        required_issuer_phrases=['10.3.1', '2023年度'],
        valid_from='2023-09-04', valid_until='2024-04-30')
    text = ('深圳证券交易所创业板股票上市规则(2023年8月修订)\n'
        '10.3.3上市公司出现第10.3.1条规定情形的，于公告后停牌一天。'
        '自复牌之日起，本所实施退市风险警示。10.3.4其他条文')
    issuer = ('证券代码：300116\n示例股份有限公司\n关于实施风险警示的公告\f'
        '2023年度审计触发10.3.1。实施退市风险警示的起始日：2024年4月29日。'
        '股票于2024年4月29日停牌一天，于2024年4月30日开市起复牌；'
        '自2024年4月30日复牌之日起实施退市风险警示。')
    transition = ('深圳证券交易所，2024年4月30日。上市公司在2023年年度报告披露后'
        '继续按照原规则第十章第三节实施、撤销退市风险警示或者实施终止上市。')
    return issuer, text, rule, transition


def calculate(issuer, text, rule, transition):
    return rule_based_implementation_date(issuer, text, 'sz.300116', '2024-04-29', '2024-04-29', rule, transition)


def test_only_explicit_historical_clock_schedule_and_transition_resolve_conflict():
    result = calculate(*fixture())
    assert result['effective_date'] == '2024-04-30'
    assert result['annual_report_transition_used']
    assert not result['native_flag_used_to_choose_official_date']


@pytest.mark.parametrize('change', [
    lambda i,t,r,x: (i,t,r,None),
    lambda i,t,r,x: (i,t.replace('2023年8月修订','2026年修订'),r,x),
    lambda i,t,r,x: (i,t,dict(r,board='main'),x),
    lambda i,t,r,x: (i,t,dict(r,exchange='sh'),x),
    lambda i,t,r,x: (i,t.replace('自复牌之日起','自公告之日起'),r,x),
    lambda i,t,r,x: (i.replace('2024年4月30日复牌之日起实施退市风险警示','2024年4月30日复牌之日起可能实施退市风险警示'),t,r,x),
    lambda i,t,r,x: (i.replace('证券代码：300116','证券代码：300117'),t,r,x),
    lambda i,t,r,x: (i.replace('停牌一天','拟申请停牌'),t,r,x),
    lambda i,t,r,x: (i,t,r,x.replace('2023年年度报告','2024年年度报告')),
    lambda i,t,r,x: (i.replace('2024年4月30日复牌之日起实施退市风险警示','2024年4月30日复牌之日起实施其他风险警示'),t,r,x),
    lambda i,t,r,x: (i+'2024年5月2日开市起复牌。',t,r,x),
])
def test_missing_or_inapplicable_clock_never_chooses_the_date_that_matches_native(change):
    with pytest.raises(ValueError):
        calculate(*change(*fixture()))


def later_fixture():
    header = '证券代码：603388\n示例环境股份有限公司\n'
    original = (header + '实施起始日：2024年4月30日。\f公司股票于2024年4月29日起被实施其他风险警示。'
        '公司股票于2024年4月29日停牌1天，2024年4月30日开市起复牌，2024年4月30日起实施其他风险警示。')
    later = (header + '关于公司股票被实施其他风险警示相关事项的进展公告\f'
        '公司股票于2024年4月30日起被实施其他风险警示。')
    return original, later


def test_later_actual_issuer_fact_corroborates_original_schedule_without_order_time_claim():
    result = later_issuer_implementation_date(*later_fixture(), 'sh.603388', '2024-04-27', '2024-06-01', '2024-04-29')
    assert result['effective_date'] == '2024-04-30'
    assert not result['native_flag_used_to_choose_official_date']


@pytest.mark.parametrize('change', [
    lambda a,b: (a,b.replace('示例环境股份有限公司','示例环境集团股份有限公司')),
    lambda a,b: (a,b.replace('603388','603389')),
    lambda a,b: (a,b.replace('股票于','股票将于')),
    lambda a,b: (a,b.replace('被实施','可能被实施')),
    lambda a,b: (a.replace('2024年4月30日起实施','2024年4月29日起实施'),b),
    lambda a,b: (a.replace('停牌1天','申请停牌'),b),
])
def test_later_issuer_identity_forecast_and_incompatible_schedule_fail_closed(change):
    with pytest.raises(ValueError):
        later_issuer_implementation_date(*change(*later_fixture()), 'sh.603388', '2024-04-27', '2024-06-01', '2024-04-29')
