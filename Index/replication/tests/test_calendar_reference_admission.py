import json
import pandas as pd
import pytest
from index_build.sources import digest
from merge_history_repairs import merge


@pytest.mark.parametrize('mutation',[{'new_pre_close':9.}, {'physical_entitlement_certified':True}, {'contemporaneous_download_receipt_proved':True},
    {'physical_entitlement_certified':None},{'contemporaneous_download_receipt_proved':None}])
def test_reference_certificate_cannot_rewrite_quotes_or_claim_account_receipt(tmp_path,mutation):
    source=tmp_path/'source';extra=tmp_path/'extra';source.mkdir();extra.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':{}}))
    row=dict(instrument_id='sz.000959',security_id='sz.000959',trade_date='2006-04-05',notice_date='2006-03-29',
        kind='dated_quote_and_action_terms',proof_mode='complete_calendar_terms_and_independent_bounded_quote_all_source_ticks_agree',
        old_pre_close=10.,new_pre_close=10.,old_pct_chg=0.,new_pct_chg=0.,quote_sha256='a'*64,
        calendar_fieldbook_manifest_sha256='b'*64,physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False)
    row.update(mutation);pd.DataFrame([row]).to_parquet(extra/'additional_reference_repairs.parquet')
    (extra/'summary.json').write_text(json.dumps(dict(scope='pre2025_reference_proxy_only_not_physical_entitlements',
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False)))
    (extra/'manifest.json').write_text(json.dumps({'files':{p.name:digest(p) for p in extra.iterdir()}}))
    with pytest.raises(ValueError):merge(source,extra,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('mutation',[{'new_pre_close':9.},{'reference_bonus':0.},{'contemporaneous_download_receipt_proved':None}])
@pytest.mark.parametrize('mode',['unconditional_dated_issuer_reference_level_and_independent_raw_quote',
    'unconditional_dated_issuer_formula_and_independent_raw_quote','dated_reference_event_window_and_independent_raw_quote',
    'dated_issuer_affine_reorganization_formula_and_independent_raw_quote',
    'complete_scoped_holder_plan_and_independent_raw_quote',
    'complete_scoped_holder_plan_in_event_window_and_independent_raw_quote',
    'actual_dated_issuer_rights_result_and_independent_raw_quote',
    'source_bound_virtual_distribution_formula_and_independent_raw_quote',
    'dated_cash_then_explicit_nonadjusting_reform_and_independent_raw_quote'])
def test_a_scalar_quote_does_not_prove_a_zero_stock_allocation(tmp_path,mutation,mode):
    source=tmp_path/'source';extra=tmp_path/'extra';source.mkdir();extra.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':{}}))
    row=dict(kind='primary_document',proof_mode=mode,
        old_pre_close=10.,new_pre_close=10.,old_pct_chg=0.,new_pct_chg=0.,
        physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False,
        pdf_sha256='a'*64,text_sha256='b'*64,quote_sha256='c'*64,article_code='original')
    row.update(mutation);pd.DataFrame([row]).to_parquet(extra/'additional_reference_repairs.parquet')
    (extra/'summary.json').write_text(json.dumps(dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False)))
    (extra/'manifest.json').write_text(json.dumps({'files':{p.name:digest(p) for p in extra.iterdir()}}))
    with pytest.raises(ValueError):merge(source,extra,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('mutation',[
    {'notice_date':'2006-06-01'}, {'reference_bonus':0.},
    {'new_pre_close':9.}, {'formal_trading_admission':True},
    {'contemporaneous_download_receipt_proved':None},
    {'physical_entitlement_certified':True}, {'yearbook_audit_manifest_sha256':None},
])
def test_later_yearbook_only_confirms_unchanged_historical_quote(tmp_path,mutation):
    source=tmp_path/'source';extra=tmp_path/'extra';source.mkdir();extra.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':{}}))
    row=dict(kind='primary_document',proof_mode='retrospective_official_yearbook_and_independent_raw_quote',
        old_pre_close=10.,new_pre_close=10.,old_pct_chg=0.,new_pct_chg=0.,notice_date=None,
        physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False,
        formal_trading_admission=False,original_quoted_value_unchanged=True,
        source_pdf_sha256='a'*64,source_text_sha256='b'*64,quote_sha256='c'*64,
        official_source_url='https://www.sse.com.cn/official-yearbook.pdf',
        yearbook_audit_manifest_sha256='d'*64,source_publication_year=2007,
        validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information')
    row.update(mutation);pd.DataFrame([row]).to_parquet(extra/'additional_reference_repairs.parquet')
    (extra/'summary.json').write_text(json.dumps(dict(scope='retrospective_official_quote_reference_only',
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,
        historical_publication_or_order_receipt_proved=False)))
    (extra/'manifest.json').write_text(json.dumps({'files':{p.name:digest(p) for p in extra.iterdir()}}))
    with pytest.raises(ValueError):merge(source,extra,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('mutation',[
    {'source_action_window_dates':'2006-04-03'}, {'source_action_window_dates':'2006-04-06'},
    {'source_action_window_dates':''}, {'source_event_window_verified':None},
    {'calendar_fieldbook_manifest_sha256':None},
])
def test_window_proofs_need_dated_sources_between_real_quotes_and_intervening_action_binding(tmp_path,mutation):
    source=tmp_path/'source';extra=tmp_path/'extra';source.mkdir();extra.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':{}}))
    row=dict(kind='primary_document',proof_mode='dated_reference_event_window_and_independent_raw_quote',
        old_pre_close=10.,new_pre_close=10.,old_pct_chg=0.,new_pct_chg=0.,
        physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False,
        pdf_sha256='a'*64,text_sha256='b'*64,quote_sha256='c'*64,article_code='original',
        previous_actual_date='2006-04-03',trade_date='2006-04-05',source_action_window_dates='2006-04-04',
        source_event_window_verified=True,calendar_fieldbook_manifest_sha256='d'*64)
    row.update(mutation);pd.DataFrame([row]).to_parquet(extra/'additional_reference_repairs.parquet')
    (extra/'summary.json').write_text(json.dumps(dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,source_event_window_verified=True)))
    (extra/'manifest.json').write_text(json.dumps({'files':{p.name:digest(p) for p in extra.iterdir()}}))
    with pytest.raises(ValueError):merge(source,extra,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('mutation',[
    {'notice_date':'2014-10-23'}, {'original_fact_publication_date':'2014-10-22'},
    {'whole_remaining_body_identical':False}, {'explicit_title_only_correction_verified':None},
    {'original_cancelled_version_not_controlling':False}, {'original_pdf_sha256':None},
    {'contemporaneous_download_receipt_proved':True}, {'physical_entitlement_certified':True},
    {'formal_trading_admission':True}, {'reference_rights':.2}, {'new_pre_close':9.},
])
def test_corrected_rights_admission_preserves_late_date_exact_version_bridge_and_reference_only_scope(tmp_path,mutation):
    source=tmp_path/'source';extra=tmp_path/'extra';source.mkdir();extra.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':{}}))
    row=dict(kind='primary_document',proof_mode='retrospective_corrected_rights_result_and_independent_raw_quote',
        old_pre_close=10.,new_pre_close=10.,old_pct_chg=0.,new_pct_chg=0.,
        trade_date='2014-10-23',notice_date='2014-10-24',original_fact_publication_date='2014-10-23',
        physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False,formal_trading_admission=False,
        explicit_title_only_correction_verified=True,whole_remaining_body_identical=True,
        original_cancelled_version_not_controlling=True,actual_rights_reference_scope_verified=True,
        holder_subscription_not_inferred=True,cash_dividend_not_inferred=True,actual_holder_settlement_not_proved=True,
        pdf_sha256='a'*64,text_sha256='b'*64,quote_sha256='c'*64,original_pdf_sha256='d'*64,correction_pdf_sha256='e'*64,
        article_code='updated',original_article_code='old',correction_article_code='memo',
        validation_availability='retrospective_corrected_document_not_order_time_information')
    row.update(mutation);pd.DataFrame([row]).to_parquet(extra/'additional_reference_repairs.parquet')
    (extra/'summary.json').write_text(json.dumps(dict(scope='retrospective_corrected_rights_reference_only',
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,
        contemporaneous_download_receipt_proved=False,explicit_title_only_correction_verified=True,
        whole_remaining_body_identical=True,original_cancelled_version_not_controlling=True,actual_rights_reference_scope_verified=True)))
    (extra/'manifest.json').write_text(json.dumps({'files':{p.name:digest(p) for p in extra.iterdir()}}))
    with pytest.raises(ValueError):merge(source,extra,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('mutation',[
    {'source_cash_ex_date':'2006-02-20'}, {'source_cash_ex_date':'2006-01-16'},
    {'supplement_notice_date':'2006-01-18'}, {'explicit_nonadjusting_reform_verified':False},
    {'no_adjustment_does_not_mean_zero_holder_shares':False}, {'calendar_fieldbook_manifest_sha256':None},
])
def test_cash_before_nonadjusting_reform_needs_two_dated_originals_and_distinct_price_holder_roles(tmp_path,mutation):
    source=tmp_path/'source';extra=tmp_path/'extra';source.mkdir();extra.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':{}}))
    row=dict(kind='primary_document',proof_mode='dated_cash_then_explicit_nonadjusting_reform_and_independent_raw_quote',
        old_pre_close=4.46,new_pre_close=4.46,old_pct_chg=0.,new_pct_chg=0.,notice_date='2006-02-16',
        previous_actual_date='2006-01-16',source_cash_ex_date='2006-01-17',trade_date='2006-02-20',
        physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False,
        pdf_sha256='a'*64,text_sha256='b'*64,quote_sha256='c'*64,article_code='reform',
        supplement_article='cash',supplement_pdf_sha256='d'*64,supplement_text_sha256='e'*64,
        supplement_notice_date='2006-01-10',calendar_fieldbook_manifest_sha256='f'*64,
        explicit_nonadjusting_reform_verified=True,cash_and_reform_are_distinct_dated_events=True,
        no_adjustment_does_not_mean_zero_holder_shares=True)
    row.update(mutation);pd.DataFrame([row]).to_parquet(extra/'additional_reference_repairs.parquet')
    (extra/'summary.json').write_text(json.dumps(dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,
        explicit_nonadjusting_reform_verified=True,cash_and_reform_are_distinct_dated_events=True,
        no_adjustment_does_not_mean_zero_holder_shares=True)))
    (extra/'manifest.json').write_text(json.dumps({'files':{p.name:digest(p) for p in extra.iterdir()}}))
    with pytest.raises(ValueError):merge(source,extra,tmp_path/'output')
    assert not (tmp_path/'output').exists()
