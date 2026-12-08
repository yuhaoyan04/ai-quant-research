import pytest
from index_build.history_status_dates import adjudicate_exchange_effective_dates
from index_build.history_status_dates import explicit_regulatory_implementation_dates


def example():
    event=dict(instrument_id='sh.600301',effective_date='2013-05-02',article_code='CNI1',is_st=1,notice_date='2013-05-02')
    proof=dict(instrument_id='sh.600301',original_declared_effective_date='2013-05-02',effective_date='2013-05-03',
        is_st=1,source_original_notice_date='2013-05-02',source_article_codes='CNI1',source_id='sse-factbook-2014',source_pdf_sha256='a'*64,
        source_table='delisting_risk_warning_implementation',effective_date_from_explicit_implementation_column=True,
        may_use_as_contemporaneous_signal_proof=False,historical_order_receipt_proved=False)
    return event,proof


def test_official_implementation_date_changes_no_flag_and_retains_original_interpretation():
    event,proof=example();before=dict(event)
    revised,ledger=adjudicate_exchange_effective_dates([event],[proof])
    assert event==before and revised[0]['effective_date']=='2013-05-03' and revised[0]['is_st']==event['is_st']
    assert revised[0]['original_unadjudicated_effective_date']=='2013-05-02'
    assert ledger[0]['old_interpretation_retained'] and not ledger[0]['native_flag_consulted']


@pytest.mark.parametrize('mutation',[
    {'source_table':'generic_name_change'}, {'may_use_as_contemporaneous_signal_proof':True},
    {'historical_order_receipt_proved':None}, {'source_article_codes':'OTHER'},
    {'is_st':0}, {'effective_date':'2025-01-01'},
])
def test_incomplete_wrong_scope_or_future_date_proof_cannot_adjudicate(mutation):
    event,proof=example();proof.update(mutation)
    with pytest.raises(ValueError):adjudicate_exchange_effective_dates([event],[proof])


def test_competing_official_dates_are_not_chosen_by_native_flag():
    event,proof=example();alternative=dict(proof,effective_date='2013-05-06')
    with pytest.raises(ValueError):adjudicate_exchange_effective_dates([event],[proof,alternative])


def regulatory_sources():
    issuer='证券代码：002336\n示例连锁商业集团股份有限公司\n原始实施公告'
    text=('关于示例连锁商业集团股份有限公司股票终止上市的公告。'
        '2024年4月22日，示例连锁商业集团股份有限公司（以下简称公司）因审计情形，公司股票交易被实施退市风险警示。'
        '本所决定公司股票终止上市。深圳证券交易所。')
    return issuer,text


def test_regulator_literal_date_requires_direct_authority_and_exact_original_entity():
    issuer,text=regulatory_sources()
    result=explicit_regulatory_implementation_dates(issuer,text,'sz.002336','https://www.szse.cn/disclosure/notice/company/example.html')
    assert result['effective_date']=='2024-04-22' and not result['native_flag_used_to_choose_official_date']


@pytest.mark.parametrize('mutation',[
    lambda issuer,text,url:(issuer,text,url.replace('www.szse.cn','pdf.dfcfw.com')),
    lambda issuer,text,url:(issuer.replace('002336','002337'),text,url),
    lambda issuer,text,url:(issuer,text.replace('示例连锁商业集团股份有限公司','另一公司股份有限公司'),url),
    lambda issuer,text,url:(issuer,text.replace('被实施退市风险警示','可能被实施退市风险警示'),url),
])
def test_mirror_wrong_code_other_entity_and_conditional_forecast_cannot_resolve_date(mutation):
    issuer,text=regulatory_sources();url='https://www.szse.cn/disclosure/notice/company/example.html'
    issuer,text,url=mutation(issuer,text,url)
    with pytest.raises(ValueError):explicit_regulatory_implementation_dates(issuer,text,'sz.002336',url)


@pytest.mark.parametrize('kind', ['historical_exchange_rule_and_explicit_issuer_schedule',
                                  'later_issuer_explicit_implementation_and_original_schedule'])
def test_new_source_types_require_their_own_complete_proof_and_preserve_old_date(kind):
    event,proof=example()
    proof.update(source_table=kind,effective_date_from_explicit_implementation_column=False,
        source_document_sha256='b'*64,source_rule_excerpt_sha256='c'*64,
        source_rule_clause='10.3.3',source_support_document_hashes='d'*64,
        explicit_issuer_one_day_halt_verified=True,
        explicit_issuer_resumption_and_implementation_verified=True,
        historical_rule_period_and_category_verified=True,
        exact_legal_identity_bridge_verified=True,explicit_later_issuer_past_implementation_verified=True,
        explicit_original_issuer_schedule_corroborated=True,exchange_authority_verified=False)
    revised,ledger=adjudicate_exchange_effective_dates([event],[proof])
    assert revised[0]['effective_date']=='2013-05-03' and ledger[0]['old_interpretation_retained']
    keys=(['explicit_issuer_one_day_halt_verified','historical_rule_period_and_category_verified','source_rule_excerpt_sha256']
          if kind.startswith('historical') else ['exact_legal_identity_bridge_verified',
          'explicit_later_issuer_past_implementation_verified','explicit_original_issuer_schedule_corroborated'])
    for key in keys:
        bad=dict(proof);bad[key]=None
        with pytest.raises(ValueError):adjudicate_exchange_effective_dates([event],[bad])
