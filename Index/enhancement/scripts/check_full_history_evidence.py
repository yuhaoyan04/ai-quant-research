"""Verify public full-history audit receipts without decoding raw market panels."""

import argparse
import json
from pathlib import Path

import pandas as pd

from index_build.history_seal import full_history_decision
from index_build import newspaper_reference
from index_build import sse_daily_reference
from index_build.sources import digest
from index_build.official_daily_reference import MODE, validate_archive_row
from index_paths import INDEX,ENHANCEMENT


ROOT=INDEX/json.loads((ENHANCEMENT/'config/research-stage.json').read_text())['full_history_evidence_bundle']


def verify_quality_progress(root,summary):
    a=json.loads((root/'independent/summary.json').read_text())
    c=json.loads((root/'canonical/summary.json').read_text())
    if not a['arithmetic_passed'] or a['all_factors_checked']!=61 or a['all_labels_checked']!=6:raise ValueError('Incomplete independent arithmetic')
    annual=[json.loads((root/f'independent/year-{y}.json').read_text()) for y in range(2010,2025)]
    if sum(r['rows'] for r in annual)!=summary['daily_factor_label_rows'] or any(r['status']!='PASS' or len(r['factor_max_errors'])!=61 or len(r['finite_labels'])!=6 for r in annual):raise ValueError('Missing annual checks')
    if summary['history_rows']!=summary['original_native_rows']-summary['provider_alias_original_rows_archived']+summary['calendar_only_rows']:raise ValueError('Canonical original accounting changed')
    if not c['all_original_core_fields_verified'] or c['uncertified_bar_changes']!=0:raise ValueError('Original-preservation proof failed')
    if summary['validated_repairs']+summary['remaining_unknown_connections']+summary['unknown_links_archived_as_proved_duplicate_identities']!=summary['initial_unknown_connections']:raise ValueError('Unknown connections dropped')
    remaining=pd.read_csv(root/'remaining_connections.csv')
    if len(remaining)!=summary['remaining_unknown_connections'] or remaining.duplicated(['security_id','trade_date']).any():raise ValueError('Remaining connections changed')
    if pd.read_csv(root/'unresolved_by_year.csv').rows.sum()!=len(remaining):raise ValueError('Annual gap inventory changed')
    bars=pd.read_csv(root/'certified_bar_repairs.csv')
    if len(bars)!=summary['certified_changed_bars'] or bars.duplicated(['security_id','trade_date']).any():raise ValueError('Certified bar accounting changed')
    raw=json.loads((root/'candidate_raw_manifest.json').read_text())
    if raw['history_sha256']!=c['candidate_history_sha256'] or raw['rows']!=a['rows']:raise ValueError('Candidate lineage changed')
    census=json.loads((root/'census/summary.json').read_text())
    if census['candidate_history_sha256']!=raw['history_sha256']:raise ValueError('Independent ST census refers to another candidate')
    if 'additional_historical_reference_certificates' in summary:
        folder=root/'historical_reference_certificates';proofs=pd.read_csv(folder/'reference_only_certificates.csv',dtype={'official_security_id': str})
        packets=json.loads((folder/'source_manifest_hashes.json').read_text())
        count=sum(json.loads((folder/f'{name}.json').read_text())['certified'] for name in packets)
        if len(proofs)!=count or count!=summary['additional_historical_reference_certificates'] or proofs.duplicated(['instrument_id','trade_date']).any():
            raise ValueError('Additional quotation certificate accounting changed')
        if not proofs.physical_entitlement_certified.eq(False).all() or not proofs.contemporaneous_download_receipt_proved.eq(False).all():
            raise ValueError('Retrospective quote certificates became holder or order-time evidence')
        if pd.MultiIndex.from_frame(proofs[['instrument_id','trade_date']]).isin(pd.MultiIndex.from_frame(remaining[['instrument_id','trade_date']])).any():
            raise ValueError('A certified quotation key also remains unresolved')
        for row in proofs.loc[proofs.proof_mode.isin(newspaper_reference.PRINT_MODES)].to_dict('records'):
            newspaper_reference.validate_printed_reference(row)
        for row in proofs.loc[proofs.proof_mode.eq(sse_daily_reference.MODE)].to_dict('records'):
            sse_daily_reference.validate(row)
        archive = proofs.loc[proofs.proof_mode.eq(MODE)]
        if len(archive):
            for row in archive.to_dict('records'):
                validate_archive_row(row)
            conflicts = archive.loc[archive.prior_source_conflict.eq(True), ['instrument_id','previous_actual_date','trade_date']]
            pd.testing.assert_frame_equal(conflicts.reset_index(drop=True), pd.read_csv(folder/'unresolved_prior_bars.csv'))
            inputs = json.loads((root/'acceptance_inputs.json').read_text())
            if (len(conflicts) != summary['unresolved_prior_bar_source_conflicts']
                    or len(conflicts) != inputs['inventory']['unresolved_prior_bar_source_conflicts']):
                raise ValueError('Prior bar conflicts removed from full history acceptance')
        corrected=proofs.loc[proofs.proof_mode.eq('retrospective_corrected_rights_result_and_independent_raw_quote')]
        if len(corrected):
            for field in ['explicit_title_only_correction_verified','whole_remaining_body_identical','original_cancelled_version_not_controlling',
                'actual_rights_reference_scope_verified','holder_subscription_not_inferred','cash_dividend_not_inferred','actual_holder_settlement_not_proved']:
                if not corrected[field].eq(True).all():raise ValueError('Corrected rights reference lost exact equivalence or holder scope')
            if (not corrected.original_fact_publication_date.eq(corrected.trade_date).all() or
                not corrected.trade_date.lt(corrected.notice_date).all() or
                not corrected.formal_trading_admission.eq(False).all() or
                not corrected.validation_availability.eq('retrospective_corrected_document_not_order_time_information').all()):
                raise ValueError('Later corrected document became contemporaneous trading evidence')
            if corrected[['original_pdf_sha256','correction_pdf_sha256','original_article_code','correction_article_code']].isna().any().any():raise ValueError('Correction source bridge missing')
        virtual=proofs.loc[proofs.proof_mode.eq('source_bound_virtual_distribution_formula_and_independent_raw_quote')]
        if len(virtual):
            for field in ['exact_legal_identity_and_plan_bridge_verified','all_pricing_terms_source_bound',
                'declared_virtual_pricing_distinct_from_holder_terms','professional_application_is_not_exchange_approval']:
                if not virtual[field].eq(True).all():raise ValueError('Virtual pricing lost exact plan pairing or distinct holder/approval scope')
            if virtual[['supplement_article','supplement_pdf_sha256','supplement_text_sha256','supplement_notice_date']].isna().any().any():raise ValueError('Virtual pricing supplement bindings missing')
            if not virtual.supplement_notice_date.le(virtual.trade_date).all():raise ValueError('Late supplement was used as dated primary input')
        staged=proofs.loc[proofs.proof_mode.eq('dated_cash_then_explicit_nonadjusting_reform_and_independent_raw_quote')]
        if len(staged):
            for field in ['explicit_nonadjusting_reform_verified','cash_and_reform_are_distinct_dated_events','no_adjustment_does_not_mean_zero_holder_shares']:
                if not staged[field].eq(True).all():raise ValueError('Non-adjusting reform became zero holder entitlement')
            if not (staged.previous_actual_date.lt(staged.source_cash_ex_date)&staged.source_cash_ex_date.lt(staged.trade_date)&staged.supplement_notice_date.lt(staged.source_cash_ex_date)).all():raise ValueError('Cash/reform event chronology changed')
            if staged[['supplement_article','supplement_pdf_sha256','supplement_text_sha256','calendar_fieldbook_manifest_sha256']].isna().any().any():raise ValueError('Cash/reform source bindings missing')
    if 'historical_holder_stock_field_counts' in summary:
        holdings=pd.read_csv(root/'entitlements/event_decisions.csv')
        ratio_receipt=json.loads((root/'share_ratios/summary.json').read_text())
        root_receipts=json.loads((root/'manifest.json').read_text())['source_manifests']
        if root_receipts['entitlements'] not in ratio_receipt['source_manifests'].values():
            raise ValueError('Independent registration-date check refers to another holder ledger')
        def ratios(status):
            return holdings.loc[holdings.status.eq(status),'unambiguous_actual_bonus']
        if (holdings.duplicated(['instrument_id','trade_date']).any()
                or holdings.status.value_counts().to_dict()!=summary['historical_holder_stock_field_counts']
                or not ratios('UNAMBIGUOUS_FLOATING_SHARE_RATIO').gt(0).all()
                or not ratios('EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION').eq(0).all()
                or not ratios('CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS').isna().all()):
            raise ValueError('Historical stock ratios, explicit zeroes and pending fields do not reconcile')
    if (root/'entitlements/open_stock_fields.csv').exists():
        open_rows=pd.read_csv(root/'entitlements/open_stock_fields.csv').set_index(['instrument_id','trade_date'])
        expected=holdings.loc[holdings.status.eq('CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS')].set_index(['instrument_id','trade_date'])
        if (not open_rows.index.sort_values().equals(expected.index.sort_values())
                or int(open_rows.notna().any(axis=1).sum())!=summary['open_stock_field_cases_with_source_context']):
            raise ValueError('Pending shareholder audit keys or documented event contexts changed')
    if (root/'prior_bar_review/summary.json').exists():
        fact=json.loads((root/'prior_bar_review/summary.json').read_text())
        conflicts=pd.read_csv(root/'historical_reference_certificates/unresolved_prior_bars.csv')
        if (fact['status']!='UNRESOLVED_PREDECESSOR_BAR_CONFLICT'
                or not ((conflicts.instrument_id==fact['security']) & (conflicts.previous_actual_date==fact['trade_date'])).any()
                or not fact['public_summary_only']):
            raise ValueError('Detailed prior bar review is missing from open conflict ledger')
    if (root/'reorganization_holders/summary.json').exists():
        folder=root/'reorganization_holders'
        meta=json.loads((folder/'summary.json').read_text())
        rows=pd.read_csv(folder/'share_allocations.csv')
        receipts=json.loads((root/'manifest.json').read_text())['source_manifests']
        if (rows.duplicated(['instrument_id','trade_date']).any() or len(rows)!=meta['events']
                or len(rows)!=summary['issuer_reorganization_holder_share_events']
                or receipts['distributions'] not in meta['source_manifests'].values()
                or rows.old_holder_new_share_status.value_counts().to_dict()!=meta['old_holder_share_statuses']
                or rows.allocation_status.value_counts().to_dict()!=meta['investor_plus_creditor_allocation_statuses']
                or not rows.actual_cash_receipt_verified.eq(False).all()
                or not rows.actual_new_shares_registered_to_individual_account_verified.eq(False).all()
                or meta['full_historical_wealth_certified'] or meta['strategy_test_state']!='SEALED'):
            raise ValueError('Issuer share allocation ledger or account evidence scope changed')
    if (root/'holder_registration/summary.json').exists():
        fact=json.loads((root/'holder_registration/summary.json').read_text())
        receipts=json.loads((root/'manifest.json').read_text())['source_manifests']
        if (fact['allocation_packet_manifest_sha256']!=receipts['reorganization_holders']
                or fact['eligible_holder_registered_shares']+fact['administrator_registered_shares']!=fact['total_registered_shares']
                or fact['eligible_holder_registered_shares']!=summary['issuer_confirmed_registered_eligible_holder_shares']
                or fact['named_account_delivery_proved'] or fact['individual_rounding_outcome_proved']
                or fact['formal_trading_admission'] or fact['strategy_test_state']!='SEALED'):
            raise ValueError('Issuer class-level registration is inconsistent')
    if (root/'rights_listing/summary.json').exists():
        fact = json.loads((root/'rights_listing/summary.json').read_text())
        receipts = json.loads((root/'manifest.json').read_text())['source_manifests']
        rights = pd.read_csv(root/'rights_pricing/connection_decisions.csv')
        match = rights.loc[rights.instrument_id.eq(fact['instrument_id']) & rights.trade_date.eq(fact['trade_date'])]
        if (len(match)!=1 or match.iloc[0].source_result_article != fact['issue_result']
                or fact['rights_source_manifest_sha256'] != receipts['rights_pricing']
                or fact['issuer_document_confirms_actual_listing'] is not True
                or not fact['trade_date'] < fact['confirmed_listing_date'] <= fact['issuer_confirmation_publication_date']
                or summary['rights_actual_listing_date_confirmed'] != fact['confirmed_listing_date']
                or any(fact[k] is not False for k in ['holder_subscription_proved','individual_account_credit_date_proved','physical_account_admission'])
                or fact['strategy_test_state'] != 'SEALED' or fact['new_fits'] or fact['new_backtests']):
            raise ValueError('Retrospective rights listing evidence exceeded its source and scope')
    if (root/'reference_windows/summary.json').exists():
        windows=json.loads((root/'reference_windows/summary.json').read_text());rows=pd.read_csv(root/'reference_windows/connection_decisions.csv')
        if (not windows['all_passed'] or len(rows)!=windows['connections'] or len(rows)!=summary['explicit_reference_event_windows_independently_rechecked']
            or not rows.status.eq('SOURCE_DATED_REFERENCE_WINDOW_PASSED').all() or windows['original_prices_changed'] or windows['new_fits'] or windows['new_backtests']):
            raise ValueError('Explicit reference event-date recheck is incomplete')
        points=proofs.loc[proofs.proof_mode.eq('dated_reference_event_window_and_independent_raw_quote'),['instrument_id','trade_date']]
        if set(points.itertuples(index=False,name=None))!=set(rows[['instrument_id','trade_date']].itertuples(index=False,name=None)):
            raise ValueError('Rechecked source windows do not cover exactly the admitted point references')
    if (root/'official_status_dates/summary.json').exists():
        reviewed=pd.read_csv(root/'census/explicit_exchange_date_adjudications.csv')
        cases=len(reviewed[['instrument_id','original_effective_date']].drop_duplicates())
        if cases!=census.get('source_date_cases_adjudicated',census['explicit_exchange_date_cases_adjudicated']) or cases!=summary.get('ST_source_date_cases_adjudicated',summary.get('ST_cases_adjudicated_by_explicit_exchange_effective_date',summary['ST_cases_adjudicated_by_explicit_exchange_implementation_column'])):
            raise ValueError('Source implementation-date review accounting changed')
        if census.get('source_date_cases_adjudicated') is not None and cases!=census['explicit_exchange_date_cases_adjudicated']+census['historical_rule_date_cases_adjudicated']+census.get('later_issuer_date_cases_adjudicated',0):
            raise ValueError('Explicit exchange dates and historical-rule interpretations were conflated')
        if reviewed.native_flag_consulted.any() or reviewed.may_use_as_contemporaneous_signal_proof.any() or not reviewed.old_interpretation_retained.all():
            raise ValueError('Official date review selected by native flags, lost old text or claimed contemporaneous receipt')
    reserved=json.loads((root/'reserve/summary.json').read_text())
    if not reserved['operational_quality_checks_passed'] or any(y['status']!='PASS' or y['missing_st'] or y['uncertified_price_changes'] for y in reserved['years']):raise ValueError('Isolated market QA failed')
    halt=json.loads((root/'reserved_halts/summary.json').read_text())
    days=pd.read_csv(root/'reserved_halts/verified_halt_days.csv')
    if halt['remaining_missing_sessions'] or len(days)!=halt['verified_missing_sessions'] or len(days)!=summary['reserved_missing_days_proved']:raise ValueError('Reserved halt accounting changed')
    for key in ['reserve','calendar','actions']:
        meta=json.loads((root/key/'summary.json').read_text())
        if meta['new_fits'] or meta['new_backtests'] or meta['strategy_outcomes_evaluated'] or meta.get('factor_or_label_columns_decoded',meta.get('decoded_label_or_factor_columns',0)):
            raise ValueError('Isolated data QA crossed into model outcomes')
    if summary.get('bundle_schema_version')==5:
        d=json.loads((root/'distributions/summary.json').read_text());p=json.loads((root/'pricing/summary.json').read_text())
        reviewed=json.loads((root/'reviewed_actual/summary.json').read_text());v=json.loads((root/'volume_format/summary.json').read_text())
        if sum(d['event_statuses'].values())!=d['events'] or sum(d['connection_statuses'].values())!=d['connections']:raise ValueError('Company-action cohorts do not close')
        if d['connections']!=summary['reserved_corporate_action_connections'] or p['target_connections']!=d['connection_statuses'].get('CROSS_CHECKED_ACTUAL_TERMS_QUOTED_REFERENCE_DIFFERS',0):raise ValueError('Primary pricing cohort changed')
        explained=summary['reserved_connections_explained_by_actual_terms']+summary['reserved_connections_explained_by_distinct_primary_pricing_terms']+summary.get('reserved_connections_explained_by_nonordinary_primary_pricing',0)
        if explained+summary['reserved_reference_connections_still_requiring_review']!=d['connections']:raise ValueError('Reference case accounting does not close')
        pending=pd.read_csv(root/'distributions/reference_cases_requiring_review.csv');fields=pd.read_csv(root/'distributions/actual_field_cases_requiring_review.csv')
        if len(pending)!=summary['reserved_reference_connections_still_requiring_review'] or pending.duplicated(['instrument_id','trade_date']).any():raise ValueError('Open reference cases were dropped')
        added=summary.get('reviewed_primary_actual_distribution_additional_cases',reviewed['events'])
        if len(fields)!=summary['reserved_actual_field_cases_after_primary_review'] or len(fields)+added!=summary['reserved_actual_field_cases_before_primary_review']:raise ValueError('Reviewed actual fields do not close')
        volume=pd.read_csv(root/'volume_format/format_decisions.csv')
        if len(volume)!=v['stock_years'] or volume.automatic_bar_override.any() or v['candidate_changed']:raise ValueError('Volume format diagnosis changed native data')
        for meta in [d,p,reviewed,v]:
            if meta['new_fits'] or meta['new_backtests'] or meta['strategy_test_state']!='SEALED' or meta.get('factor_or_label_columns_decoded',0) or meta.get('stock_or_portfolio_returns_computed',0) or meta.get('strategy_returns_computed',0):
                raise ValueError('Company-action audit decoded strategy outcomes')
        if summary['reserved_company_action_chain_certified'] or summary['physical_entitlements_certified']:raise ValueError('Field checks falsely became full physical-account certification')
        special_keys=set()
        for key,success in [('nonordinary_pricing','PRIMARY_SCALAR_REFERENCE_MATCHES_NATIVE_QUOTE'),('rights_pricing','RIGHTS_ONLY_REFERENCE_FORMULA_MATCHES_NATIVE')]:
            if not (root/key/'summary.json').exists():continue
            meta=json.loads((root/key/'summary.json').read_text());rows=pd.read_csv(root/key/'connection_decisions.csv')
            if len(rows)!=meta['connections'] or rows.status.value_counts().to_dict()!=meta['statuses'] or rows.duplicated(['instrument_id','trade_date']).any():raise ValueError('Special reference accounting changed')
            if any(meta[k] for k in ['new_fits','new_backtests','stock_or_portfolio_returns_computed','factor_or_label_columns_decoded','full_physical_account_admission']) or meta['strategy_test_state']!='SEALED':raise ValueError('Special reference proof became strategy or account admission')
            passed=set(rows.loc[rows.status.eq(success),['instrument_id','trade_date']].itertuples(index=False,name=None))
            if special_keys&passed:raise ValueError('Repeated special reference certification')
            special_keys|=passed
        if len(special_keys)!=summary.get('reserved_connections_explained_by_nonordinary_primary_pricing',0):raise ValueError('Special reference count does not close')
    if (root/'census/supplement_implementation_dependencies.csv').exists():
        census=json.loads((root/'census/summary.json').read_text())
        linked=pd.read_csv(root/'census/supplement_implementation_dependencies.csv')
        later=pd.read_csv(root/'census/undated_notice_retrospective_date_evidence.csv')
        if len(linked)!=census['supplements_linked_to_exact_dated_implementation_original'] or len(later)!=census['undated_notices_with_later_explicit_issuer_date_evidence']:
            raise ValueError('Linked ST original accounting changed')
        if later.may_use_as_contemporaneous_signal_proof.any() or later.contemporaneous_effective_date_receipt_proved.any():raise ValueError('Retrospective ST fact became a historical signal receipt')
        linked_states=pd.concat([linked.status,later.status]).value_counts().to_dict()
        if linked_states!=census['linked_document_fact_state_decisions'] or sum(n for k,n in linked_states.items() if k!='MATCH')!=summary['independent_ST_linked_fact_cases_open']:
            raise ValueError('Linked ST state comparisons changed')
        old=pd.read_csv(root/'census/superseded_in_document_event_interpretations.csv')
        if len(old)!=census['superseded_interpretations_retained'] or old.controlling_for_document_day.any():raise ValueError('Superseded source interpretations were dropped or readmitted')
    for key in ['share_ratios','primary_levels']:
        if (root/key/'summary.json').exists():
            meta=json.loads((root/key/'summary.json').read_text());rows=pd.read_csv(root/key/'connection_decisions.csv')
            if rows.status.value_counts().to_dict()!=meta['statuses'] or meta['new_fits'] or meta['new_backtests'] or meta['strategy_test_state']!='SEALED':raise ValueError('Primary-source field audit changed scope or accounting')
            if meta.get('full_physical_account_admission',False) or meta.get('original_prices_changed',False) or meta.get('automatic_reference_overrides',0):raise ValueError('Primary field statements became automatic quote or account admission')
    correction=root/'primary_levels/explicit_reference_price_correction_dependencies.csv'
    if correction.exists():
        rows=pd.read_csv(correction)
        meta=json.loads((root/'primary_levels/summary.json').read_text())
        if len(rows)!=meta['explicit_price_correction_dependencies'] or rows.native_price_used_to_select_correction.any() or not rows.original_statement_retained.all() or not rows.exact_original_identity_and_literal_clause_verified.all():
            raise ValueError('Issuer reference correction lost its original, identity or source-only determination')
        if rows.may_use_as_contemporaneous_download_receipt.any() or not (rows.original_publication_date.le(rows.correction_notice_date)&rows.correction_notice_date.le(rows.trade_date)).all():
            raise ValueError('Issuer correction chronology or receipt scope changed')
    methods=root/'historical_reference_certificates/source_methods.json'
    if methods.exists():
        for row in json.loads(methods.read_text()):
            if row['physical_entitlements_certified'] or row['contemporaneous_download_receipt_proved'] or row['independent_Sina_ex_reference_claimed'] or row['independent_Sina_reported_percentage_claimed']:
                raise ValueError('Named OHLC controls became invented reference, percentage or account evidence')
            if row['quote_provider']=='sina' and not row['reference_proof_is_separate_from_raw_OHLC']:raise ValueError('Sina OHLC requires separate authoritative reference proof')
    if (root/'named_ohlc/summary.json').exists():
        raw=json.loads((root/'named_ohlc/summary.json').read_text())
        if (raw['statuses']!={'EXACT':raw['bar_field_comparisons']} or raw['bar_field_comparisons']!=8*raw['connections']
            or raw['connections']!=summary['independent_raw_OHLC_control_connections'] or raw['bar_field_comparisons']!=summary['independent_raw_OHLC_control_fields']
            or raw['original_prices_changed'] or raw['new_fits'] or raw['new_backtests'] or raw['strategy_outcomes_evaluated']):
            raise ValueError('Named raw-OHLC cohort checks changed')
    inputs=json.loads((root/'acceptance_inputs.json').read_text())
    reserved_inputs=inputs['reserved']
    if 'observed_reference_quote_checks_passed' in reserved_inputs:
        quote_complete=(summary['reserved_corporate_action_connections']>0 and summary['reserved_reference_connections_still_requiring_review']==0)
        if (reserved_inputs['observed_reference_quote_checks_passed']!=quote_complete
                or reserved_inputs['company_action_chain_certified']!=d['full_physical_account_admission']
                or reserved_inputs['market_data_quality_certified']!=all(
                    reserved_inputs[k] is True for k in ['operational_quality_checks_passed','observed_reference_quote_checks_passed','company_action_chain_certified'])):
            raise ValueError('Reserved market acceptance does not match component evidence')
    gate=full_history_decision(**inputs)
    if gate!=json.loads((root/'decision.json').read_text()):raise ValueError('Completion gate disagrees with evidence')
    stage=json.loads((ENHANCEMENT/'config/research-stage.json').read_text())
    if stage['test_access_authorized'] or not stage['test_data_remain_sealed']:raise ValueError('Final strategy test gate changed')
    if root.resolve()==ROOT.resolve() and (stage['full_history_evidence_sha256']!=digest(root/'manifest.json') or (INDEX/stage['full_history_evidence_bundle']).resolve()!=root.resolve()):raise ValueError('Active data QA evidence changed')
    if any(summary[k]!=0 for k in ['new_fits','new_backtests','reserved_strategy_outcomes_evaluated','reserved_factor_or_label_columns_decoded']) or summary['candidate_promoted_to_active_research']:raise ValueError('Data-only scope or promotion changed')
    print('Canonical originals, 15 annual formula audits, isolated market QA and open evidence gates verified')
    return gate


def verify(root):
    for name,sha in json.loads((root/'manifest.json').read_text())['files'].items():
        if digest(root/name)!=sha:raise ValueError(f'Changed public full-history evidence: {name}')
    summary=json.loads((root/'summary.json').read_text())
    if summary.get('bundle_schema_version') in [4,5]:return verify_quality_progress(root,summary)
    arithmetic=json.loads((root/'independent_candidate/summary.json').read_text())
    if not arithmetic['arithmetic_passed'] or arithmetic['all_factors_checked']!=61 or arithmetic['all_labels_checked']!=6:
        raise ValueError('Incomplete independent arithmetic coverage')
    annual=[json.loads((root/f'independent_candidate/year-{y}.json').read_text()) for y in range(2010,2025)]
    calendar_rows=summary.get('calendar_only_rows',0)
    if sum(r['rows'] for r in annual)!=12448093+calendar_rows or any(r['status']!='PASS' or len(r['factor_max_errors'])!=61 or len(r['finite_labels'])!=6 for r in annual):
        raise ValueError('Missing annual factor or label checks')
    if summary['history_rows']!=13916308+calendar_rows or summary['validated_repairs']+summary['remaining_unknown_connections']!=summary['initial_unknown_connections']:
        raise ValueError('Incomplete full-history accounting')
    remaining=pd.read_csv(root/'remaining_connections.csv')
    if remaining.duplicated(['security_id','trade_date']).any() or len(remaining)!=summary['remaining_unknown_connections']:
        raise ValueError('Unresolved rows were dropped or duplicated')
    byyear=pd.read_csv(root/'unresolved_by_year.csv')
    if byyear.rows.sum()!=len(remaining):raise ValueError('Unresolved count differs from annual inventory')
    gaps=pd.read_csv(root/'internal_session_gaps.csv')
    if gaps.missing_sessions.sum()!=summary['internal_missing_sessions']+calendar_rows:raise ValueError('Missing session accounting changed')
    if calendar_rows:
        intervals=pd.read_csv(root/'status_proofs/verified_halt_intervals.csv')
        halt=pd.read_csv(root/'status_proofs/verified_halt_days.csv')
        if len(halt)!=calendar_rows or halt.duplicated(['security_id','trade_date']).any() or not halt.evidence_verified.all():
            raise ValueError('Proved halt ledger changed')
        if halt.observed_quote.any() or halt.execution_allowed.any() or intervals.missing_sessions.sum()!=len(halt):
            raise ValueError('Halt days became observations or executions')
        expected=[]
        # Rebuild each missing-day count from the recorded interval boundaries.
        for gap in gaps.itertuples(index=False):
            proof=intervals.loc[intervals.security_id.eq(gap.security_id)&intervals.resume.eq(gap.trade_date)]
            if len(proof)!=1 or int(proof.missing_sessions.item())!=int(gap.missing_sessions):
                raise ValueError('Missing interval not covered exactly once')
            selected=halt.loc[halt.security_id.eq(gap.security_id)&halt.trade_date.ge(proof.first_missing.item())&halt.trade_date.lt(gap.trade_date)]
            if len(selected)!=int(gap.missing_sessions):raise ValueError('Halt ledger does not match interval')
            expected.extend(selected.index)
        if sorted(expected)!=list(range(len(halt))):raise ValueError('Unexpected halt ledger days')
        scope=json.loads((root/'status_proofs/normal_status_scope.json').read_text())
        if scope['classification']!='retrospectively_reconstructed_normal' or scope['original_point_in_time_receipt_proved'] or scope['formal_trading_admission']:
            raise ValueError('Reconstructed status upgraded to original point-in-time proof')
        if scope['start']!='2021-11-15' or scope['end_exclusive']!='2025-01-01' or scope['first_warning_effective']!='2025-05-06':
            raise ValueError('Risk-warning reconstruction escaped its historical scope')
        if len(scope['warning_notices'])!=2 or any(r['effective_date']!='2025-05-06' for r in scope['warning_notices']):
            raise ValueError('First-warning issuer evidence changed')
    status=pd.read_csv(root/'status_coverage.csv')
    if status.missing_status_rows.sum()!=summary['missing_historical_st_status_rows']:raise ValueError('Status gaps changed')
    native=pd.read_csv(root/'native_inventory_by_year.csv')
    if native.rows.sum()+calendar_rows!=summary['history_rows'] or set(native.year)!=set(range(2006,2025)):raise ValueError('Native history range incomplete')
    levels=pd.read_csv(root/'explicit_primary_reference_levels.csv')
    if len(levels[['instrument_id','trade_date']].drop_duplicates())!=summary['primary_reference_levels_separate_from_entitlements']:
        raise ValueError('Primary reference count changed')
    if levels.applied_to_history.any() or levels.holder_entitlement_proved.any():raise ValueError('Reorganization reference levels falsely became distributions')
    reserved=json.loads((root/'reserved_metadata/summary.json').read_text())
    if reserved['decoded_market_rows']!=0 or reserved['market_data_quality_certified']:raise ValueError('Reserved footer audit scope changed')
    keys=json.loads((root/'reserved_key_metadata/summary.json').read_text())
    if keys['decoded_price_volume_or_return_columns']!=0 or keys['new_strategy_evaluations']!=0:
        raise ValueError('Reserved identity metadata audit scope changed')
    if any(r['unexplained_operational_key_differences']!=0 for r in keys['years']):raise ValueError('Unexplained source key differences remain')
    inventory=dict(internal_missing_sessions=summary['internal_missing_sessions'],source_instruments_absent_native=summary['source_instruments_absent_native'],
                   missing_status_rows=summary['missing_historical_st_status_rows'])
    gate=full_history_decision(arithmetic,inventory,reserved)
    if gate!=json.loads((root/'decision.json').read_text()):raise ValueError('Full-history gate does not match the evidence')
    stage=json.loads((ENHANCEMENT/'config/research-stage.json').read_text())
    if root.resolve()==ROOT.resolve():
        if stage['full_history_evidence_sha256']!=digest(root/'manifest.json') or (INDEX/stage['full_history_evidence_bundle']).resolve()!=root.resolve():
            raise ValueError('Active full-history evidence changed')
    if stage['test_access_authorized'] or not stage['test_data_remain_sealed']:raise ValueError('Final-test gate changed')
    if any(summary[k]!=0 for k in ['new_fits','new_backtests','reserved_strategy_outcomes_evaluated']):raise ValueError('Data-only scope changed')
    print('All historical years, native formulas, repair accounting, unresolved rows and separate full-history gate verified')
    return gate


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,default=ROOT)
    p.add_argument('--require-global-seal',action='store_true');a=p.parse_args();result=verify(a.bundle)
    if a.require_global_seal and not result['complete_global_history_sealed']:raise SystemExit(2)
