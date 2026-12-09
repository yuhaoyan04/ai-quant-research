"""Compose additional primary proofs without losing any unresolved historical row."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import pandas as pd

from index_build import newspaper_reference
from index_build import sse_daily_reference
from index_build.sources import digest
from index_build.official_daily_reference import MODE, validate_archive_row, validate_archive_prices
from audit_full_history import validate_files
from build_clean_features import write


def merge(source,additional,output):
    if output.exists():raise ValueError('Use a new immutable repair audit')
    validate_files(source);meta=validate_files(additional)
    extra=pd.read_parquet(additional/'additional_reference_repairs.parquet')
    if extra.empty:raise ValueError('No additional verified events')
    allowed={'actual_rights_primary_document','primary_document','source_schema_reference_correction','dated_quote_and_action_terms'}
    if not extra.kind.isin(allowed).all():raise ValueError('Unrecognized additional proof category')
    calendar=extra.kind.eq('dated_quote_and_action_terms')
    if calendar.any():
        selected=extra.loc[calendar];evidence=json.loads((additional/'summary.json').read_text())
        if evidence['scope']!='pre2025_reference_proxy_only_not_physical_entitlements' or evidence['original_prices_changed'] or evidence['physical_entitlements_certified'] or evidence['formal_trading_admission']:
            raise ValueError('Calendar certificate exceeded retrospective quote-proxy scope')
        if not selected.proof_mode.eq('complete_calendar_terms_and_independent_bounded_quote_all_source_ticks_agree').all():raise ValueError('Incomplete calendar/quote proof')
        if not selected.old_pre_close.eq(selected.new_pre_close).all() or not selected.old_pct_chg.eq(selected.new_pct_chg).all():raise ValueError('Calendar certificate changed raw quote values')
        if (selected.quote_sha256.isna().any() or selected.calendar_fieldbook_manifest_sha256.isna().any()
            or not selected.physical_entitlement_certified.eq(False).all() or not selected.contemporaneous_download_receipt_proved.eq(False).all()):
            raise ValueError('Missing source binding or false account/receipt admission')
    scalar=extra.kind.eq('primary_document')&extra.proof_mode.isin([
        'unconditional_dated_issuer_reference_level_and_independent_raw_quote',
        'unconditional_dated_issuer_formula_and_independent_raw_quote',
        'dated_reference_event_window_and_independent_raw_quote',
        'dated_issuer_affine_reorganization_formula_and_independent_raw_quote',
        'complete_scoped_holder_plan_and_independent_raw_quote',
        'complete_scoped_holder_plan_in_event_window_and_independent_raw_quote',
        'actual_dated_issuer_rights_result_and_independent_raw_quote',
        'source_bound_virtual_distribution_formula_and_independent_raw_quote',
        'dated_cash_then_explicit_nonadjusting_reform_and_independent_raw_quote'])
    if scalar.any():
        selected=extra.loc[scalar];evidence=json.loads((additional/'summary.json').read_text())
        if evidence['scope']!='pre2025_dated_primary_reference_proxy_only_not_holder_returns' or evidence['original_prices_changed'] or evidence['physical_entitlements_certified'] or evidence['formal_trading_admission']:
            raise ValueError('Scalar reference certificate exceeded quotation-only scope')
        if not selected.old_pre_close.eq(selected.new_pre_close).all() or not selected.old_pct_chg.eq(selected.new_pct_chg).all():raise ValueError('Scalar reference certificate changed raw quotations')
        if not selected.physical_entitlement_certified.eq(False).all() or not selected.contemporaneous_download_receipt_proved.eq(False).all():raise ValueError('Scalar reference became account/receipt evidence')
        if selected[['pdf_sha256','text_sha256','quote_sha256','article_code']].isna().any().any():raise ValueError('Missing scalar original/quote binding')
        for field in ['reference_cash','reference_bonus','reference_rights','reference_subscription_price']:
            if field in selected and selected[field].notna().any():raise ValueError('Scalar price was converted into holder parameters')
        windows=selected.loc[selected.proof_mode.isin(['dated_reference_event_window_and_independent_raw_quote','complete_scoped_holder_plan_in_event_window_and_independent_raw_quote'])]
        if len(windows):
            if evidence.get('source_event_window_verified') is not True or not windows.source_event_window_verified.eq(True).all():raise ValueError('Missing source-only event-window proof')
            if windows.calendar_fieldbook_manifest_sha256.isna().any():raise ValueError('Missing intervening-action source binding')
            for row in windows.itertuples(index=False):
                days=row.source_action_window_dates.split(';')
                if not days or not all(row.previous_actual_date<d<=row.trade_date<'2025-01-01' for d in days):
                    raise ValueError('Source reference dates are outside the interval between actual quotes')
        affine=selected.loc[selected.proof_mode.eq('dated_issuer_affine_reorganization_formula_and_independent_raw_quote')]
        if len(affine):
            if evidence.get('exact_legal_identity_and_plan_bridge_verified') is not True or evidence.get('all_pricing_terms_source_bound') is not True:
                raise ValueError('Missing exact plan identity or explicitly typed formula inputs')
            if affine[['supplement_article','supplement_pdf_sha256']].isna().any().any() or not affine.exact_legal_identity_and_plan_bridge_verified.eq(True).all() or not affine.all_pricing_terms_source_bound.eq(True).all():
                raise ValueError('Supplement cannot supply fields without a complete source/identity bridge')
        holder=selected.loc[selected.proof_mode.isin(['complete_scoped_holder_plan_and_independent_raw_quote','complete_scoped_holder_plan_in_event_window_and_independent_raw_quote'])]
        if len(holder):
            if evidence.get('all_plan_parameters_explicit') is not True or evidence.get('zero_legs_from_complete_scheme') is not True:
                raise ValueError('Holder plan parameters and zero allocations require the complete source scheme')
            if (not holder.all_plan_parameters_explicit.eq(True).all() or not holder.zero_legs_from_complete_scheme.eq(True).all()
                or holder.source_holder_scope.isna().any() or not holder.actual_holder_settlement_not_proved.eq(True).all()):
                raise ValueError('Missing explicit eligible-holder scope or false settlement claim')
        actual_rights=selected.loc[selected.proof_mode.eq('actual_dated_issuer_rights_result_and_independent_raw_quote')]
        if len(actual_rights):
            if evidence.get('actual_rights_reference_scope_verified') is not True:
                raise ValueError('Missing typed actual A-share rights-result proof')
            for field in ['actual_rights_reference_scope_verified','holder_subscription_not_inferred','cash_dividend_not_inferred','actual_holder_settlement_not_proved']:
                if not actual_rights[field].eq(True).all():raise ValueError('Actual issuer subscription ratio cannot supply holder take-up, dividend or settlement')
        virtual=selected.loc[selected.proof_mode.eq('source_bound_virtual_distribution_formula_and_independent_raw_quote')]
        if len(virtual):
            for field in ['exact_legal_identity_and_plan_bridge_verified','all_pricing_terms_source_bound',
                'declared_virtual_pricing_distinct_from_holder_terms','professional_application_is_not_exchange_approval']:
                if evidence.get(field) is not True or not virtual[field].eq(True).all():raise ValueError('Missing exact virtual pricing source bridge or false holder/approval scope')
            if virtual[['supplement_article','supplement_pdf_sha256','supplement_text_sha256','supplement_notice_date']].isna().any().any():raise ValueError('Missing supplementary pricing original')
            if not virtual.supplement_notice_date.le(virtual.trade_date).all():raise ValueError('Later professional source is not a dated primary pricing input')
        staged=selected.loc[selected.proof_mode.eq('dated_cash_then_explicit_nonadjusting_reform_and_independent_raw_quote')]
        if len(staged):
            for field in ['explicit_nonadjusting_reform_verified','cash_and_reform_are_distinct_dated_events','no_adjustment_does_not_mean_zero_holder_shares']:
                if evidence.get(field) is not True or not staged[field].eq(True).all():raise ValueError('Cash/reform sources do not establish distinct price and holder roles')
            if staged[['supplement_article','supplement_pdf_sha256','supplement_text_sha256','supplement_notice_date','calendar_fieldbook_manifest_sha256']].isna().any().any():raise ValueError('Cash/reform source binding missing')
            if not (staged.previous_actual_date.lt(staged.source_cash_ex_date)&staged.source_cash_ex_date.lt(staged.trade_date)&staged.supplement_notice_date.lt(staged.source_cash_ex_date)).all():
                raise ValueError('Cash and reform are outside the documented actual-quote interval')
    yearbook=extra.kind.eq('primary_document')&extra.proof_mode.eq('retrospective_official_yearbook_and_independent_raw_quote')
    if yearbook.any():
        selected=extra.loc[yearbook];evidence=json.loads((additional/'summary.json').read_text())
        if (evidence['scope']!='retrospective_official_quote_reference_only'
            or any(evidence.get(k) is not False for k in ['original_prices_changed','physical_entitlements_certified',
                'formal_trading_admission','historical_publication_or_order_receipt_proved'])):
            raise ValueError('Yearbook certificate exceeded retrospective quotation-only scope')
        if not selected.old_pre_close.eq(selected.new_pre_close).all() or not selected.old_pct_chg.eq(selected.new_pct_chg).all():
            raise ValueError('Retrospective yearbook cannot rewrite raw quotes')
        if any(not selected[k].eq(False).all() for k in ['physical_entitlement_certified',
            'contemporaneous_download_receipt_proved','formal_trading_admission']):
            raise ValueError('Yearbook is not holder or historical order evidence')
        if not selected.original_quoted_value_unchanged.eq(True).all() or selected.notice_date.notna().any():
            raise ValueError('Do not fabricate contemporaneous publication dates for yearbooks')
        if selected[['source_pdf_sha256','source_text_sha256','quote_sha256','official_source_url',
            'yearbook_audit_manifest_sha256','source_publication_year']].isna().any().any():
            raise ValueError('Missing yearbook/quote source binding')
        if not selected.validation_availability.eq('retrospective_source_verifies_existing_quote_not_order_time_information').all():
            raise ValueError('Missing retrospective source convention')
        for field in ['reference_cash','reference_bonus','reference_rights','reference_subscription_price']:
            if field in selected and selected[field].notna().any():raise ValueError('Yearbook quote is not holder parameters')
    archive = extra.kind.eq('primary_document') & extra.proof_mode.eq(MODE)
    if archive.any():
        selected = extra.loc[archive]
        evidence = json.loads((additional/'summary.json').read_text())
        if (evidence['scope'] != 'retrospective_official_quote_reference_only'
                or any(evidence.get(k) is not False for k in ['original_prices_changed', 'physical_entitlements_certified',
                    'formal_trading_admission', 'historical_publication_or_order_receipt_proved'])
                or selected.notice_date.notna().any()):
            raise ValueError('Daily exchange archive cannot supply an order-time receipt')
        for key in ['reference_cash', 'reference_bonus', 'reference_rights', 'reference_subscription_price']:
            if key in selected and selected[key].notna().any():
                raise ValueError('Archive quote cannot supply holder allocations')
        for row in selected.to_dict('records'):
            validate_archive_row(row)
            validate_archive_prices(row)
        conflicts = json.loads((additional/'unresolved_predecessor_bar_conflicts.json').read_text())
        expected = {(r.instrument_id, r.previous_actual_date, r.trade_date) for r in selected.itertuples() if r.prior_source_conflict}
        actual = {(r['instrument_id'], r['trade_date'], r['target_date']) for r in conflicts if r['blocks_global_history_seal'] is True}
        if len(conflicts) != evidence['unresolved_predecessor_bar_conflicts'] or actual != expected or len(actual) != len(conflicts):
            raise ValueError('Unresolved prior-bar conflict lost in reference admission')
    sse = extra.kind.eq('primary_document') & extra.proof_mode.eq(sse_daily_reference.MODE)
    if sse.any():
        evidence = json.loads((additional/'summary.json').read_text())
        if (evidence['scope'] != 'retrospective_official_quote_reference_only' or any(evidence.get(k) is not False for k in
                ['original_prices_changed','physical_entitlements_certified','formal_trading_admission','historical_publication_or_order_receipt_proved'])):
            raise ValueError('Shanghai archive packet exceeded its retrospective scope')
        for row in extra.loc[sse].to_dict('records'):
            sse_daily_reference.validate(row,native=True)
            for key in ['reference_cash','reference_bonus','reference_rights','reference_subscription_price']:
                if not pd.isna(row.get(key)):
                    raise ValueError('Archive price cannot supply holder terms')
    corrected=extra.kind.eq('primary_document')&extra.proof_mode.eq('retrospective_corrected_rights_result_and_independent_raw_quote')
    if corrected.any():
        selected=extra.loc[corrected];evidence=json.loads((additional/'summary.json').read_text())
        if evidence['scope']!='retrospective_corrected_rights_reference_only' or any(evidence.get(k) is not False for k in [
            'original_prices_changed','physical_entitlements_certified','formal_trading_admission','contemporaneous_download_receipt_proved']):
            raise ValueError('Corrected rights packet exceeded retrospective reference scope')
        for field in ['explicit_title_only_correction_verified','whole_remaining_body_identical','original_cancelled_version_not_controlling','actual_rights_reference_scope_verified']:
            if evidence.get(field) is not True or not selected[field].eq(True).all():raise ValueError('Missing complete corrected-version equivalence proof')
        for field in ['holder_subscription_not_inferred','cash_dividend_not_inferred','actual_holder_settlement_not_proved']:
            if not selected[field].eq(True).all():raise ValueError('Rights reference became actual shareholder settlement')
        for field in ['physical_entitlement_certified','contemporaneous_download_receipt_proved','formal_trading_admission']:
            if not selected[field].eq(False).all():raise ValueError('Late correction became order-time or physical evidence')
        if (not selected.old_pre_close.eq(selected.new_pre_close).all() or not selected.old_pct_chg.eq(selected.new_pct_chg).all()
            or not selected.original_fact_publication_date.eq(selected.trade_date).all()
            or not (selected.trade_date.lt(selected.notice_date)&selected.notice_date.lt('2025-01-01')).all()):
            raise ValueError('Corrected version lost original prices or actual later publication date')
        if selected[['pdf_sha256','text_sha256','quote_sha256','original_pdf_sha256','correction_pdf_sha256',
            'article_code','original_article_code','correction_article_code']].isna().any().any():raise ValueError('Missing corrected rights source bindings')
        if not selected.validation_availability.eq('retrospective_corrected_document_not_order_time_information').all():raise ValueError('Missing retrospective availability label')
        for field in ['reference_cash','reference_bonus','reference_rights','reference_subscription_price']:
            if field in selected and selected[field].notna().any():raise ValueError('Rights quotation is not a holder allocation')
    paper = extra.kind.eq('primary_document') & extra.proof_mode.isin(newspaper_reference.PRINT_MODES)
    if paper.any():
        evidence = json.loads((additional/'summary.json').read_text())
        selected = extra.loc[paper]
        if (evidence['scope'] != 'retrospective_official_quote_reference_only'
                or any(evidence.get(k) is not False for k in ['original_prices_changed','physical_entitlements_certified',
                    'formal_trading_admission','historical_publication_or_order_receipt_proved'])
                or selected.notice_date.notna().any() or not selected.old_pre_close.eq(selected.new_pre_close).all()
                or not selected.old_pct_chg.eq(selected.new_pct_chg).all()):
            raise ValueError('Printed quote changed raw values or exceeded retrospective scope')
        for key in ['reference_cash','reference_bonus','reference_rights','reference_subscription_price']:
            if key in selected and selected[key].notna().any():
                raise ValueError('Newspaper reference cannot supply holder terms')
        for row in selected.to_dict('records'):
            newspaper_reference.validate_printed_reference(row)
            if float(row['derived_reference_tick']) != row['new_pre_close']:
                raise ValueError('Unique printed reference differs from native quote')
    schema=extra.kind.eq('source_schema_reference_correction')
    primary=extra.loc[~schema&~yearbook&~corrected&~archive&~paper&~sse]
    if primary.notice_date.isna().any() or not primary.notice_date.le(primary.trade_date).all():
        raise ValueError('Issuer proof is later than the historical information convention')
    if schema.any():
        quote=extra.loc[schema]
        if not quote.proof_mode.eq('whole_response_column_identity').all() or quote.quote_sha256.isna().any():
            raise ValueError('Missing whole-response schema certificate')
        if not quote.new_pre_close.sub(quote.previous_close).abs().lt(1e-8).all():
            raise ValueError('Schema-only proof cannot invent a nonidentity action')
    output.mkdir(parents=True)
    for p in source.iterdir():
        if p.is_file() and p.name not in ['manifest.json','summary.json','validated_reference_repairs.csv','validated_reference_repairs.parquet',
                                          'unresolved_reference_rows.csv','unresolved_by_year.csv','rights_formula_and_primary_proof.csv']:
            copy2(p,output/p.name)
    base=pd.read_parquet(source/'validated_reference_repairs.parquet');all_rows=pd.concat([base,extra],ignore_index=True)
    if all_rows.duplicated(['security_id','trade_date']).any():raise ValueError('Additional proofs duplicate admitted events')
    remaining=pd.read_csv(source/'unresolved_reference_rows.csv');keys=pd.MultiIndex.from_frame(extra[['security_id','trade_date']])
    before=len(remaining);remaining=remaining.loc[~pd.MultiIndex.from_frame(remaining[['security_id','trade_date']]).isin(keys)]
    if before-len(remaining)!=len(extra):raise ValueError('Some additional proofs do not resolve existing open rows')
    all_rows.to_parquet(output/'validated_reference_repairs.parquet',index=False);all_rows.to_csv(output/'validated_reference_repairs.csv',index=False)
    remaining.to_csv(output/'unresolved_reference_rows.csv',index=False)
    remaining.groupby(['exchange',remaining.trade_date.str[:4].rename('year'),'reason']).size().rename('rows').reset_index().to_csv(output/'unresolved_by_year.csv',index=False)
    rights=pd.read_csv(source/'rights_formula_and_primary_proof.csv').set_index(['instrument_id','trade_date'])
    for row in extra.itertuples(index=False):
        if row.kind!='actual_rights_primary_document':continue
        key=(row.instrument_id,row.trade_date)
        if key not in rights.index:raise ValueError('Unplanned rights case')
        rights.at[key,'primary_confirmed']=True
        for name in ['article_code','pdf_url','pdf_sha256','notice_date','text_sha256','terms_found']:rights.at[key,name]=getattr(row,name)
    rights.reset_index().to_csv(output/'rights_formula_and_primary_proof.csv',index=False)
    summary=json.loads((source/'summary.json').read_text());summary.update(validated_repairs=len(all_rows),remaining_unconfirmed=len(remaining),
        merge_source_code_sha256=digest(Path(__file__)),
        rights_primary_confirmed=int(rights.primary_confirmed.sum()),parent_audit_manifest_sha256=digest(source/'manifest.json'),
        additional_proof_manifest_sha256=digest(additional/'manifest.json'),same_day_results_admitted_for_next_session_only=True,
        added_proof_categories=extra.kind.value_counts().to_dict())
    write(output/'summary.json',summary)
    (output/'source_code').mkdir()
    copy2(Path(__file__),output/'source_code/merge_history_repairs.py')
    if sse.any():
        copy2(Path(sse_daily_reference.__file__),output/'source_code/sse_daily_reference.py')
    if paper.any():
        copy2(Path(newspaper_reference.__file__),output/'source_code/newspaper_reference.py')
    if archive.any():
        from index_build import official_daily_reference
        copy2(Path(official_daily_reference.__file__),output/'source_code/official_daily_reference.py')
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Validated repairs:',len(all_rows),'; unresolved:',len(remaining),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','additional','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();merge(a.source,a.additional,a.output)
