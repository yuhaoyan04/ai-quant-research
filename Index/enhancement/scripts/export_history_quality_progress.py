"""Publish derived QA evidence without raw panels or reserved strategy outcomes."""
import argparse
import json
from pathlib import Path
from shutil import copy2,copytree
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_seal import full_history_decision
from index_build import sse_daily_reference
from index_build.sources import digest
from index_paths import ENHANCEMENT


def run(output,activate,overrides=None,reference_packets=()):
    output=output.resolve()
    if output.exists():raise ValueError('Use a fresh public progress bundle')
    data=ENHANCEMENT/'data'
    roots=dict(candidate=data/'full-history-candidate-20261208-v8',canonical=data/'canonical-history-audit-20261208-v5',
        independent=data/'independent-full-history-candidate-audit-20261208-v1',
        status=data/'combined-historical-status-certificates-20261208-v1',census=data/'independent-census-status-audit-20261208-v6',
        reserve=data/'isolated-reserved-market-independent-audit-20261208-v1',halts=data/'isolated-reserved-halt-audit-20261208-v2',
        calendar=data/'isolated-independent-calendar-audit-20261208-v2',actions=data/'isolated-action-connections-20261208-v1',
        entitlements=data/'actual-holder-entitlement-audit-20261208-v3')
    roots.update(overrides or {})
    for key,root in roots.items():
        if key=='holder_beneficiaries':
            inventory=json.loads((root/'manifest.json').read_text())['files']
            if isinstance(inventory,list):
                registered={row['path']:row for row in inventory}
                if len(registered)!=len(inventory) or not {'summary.json','beneficiary_scope.csv'}<=registered.keys():
                    raise ValueError('Incomplete beneficiary manifest')
                for name,row in registered.items():
                    path=(root/name).resolve()
                    if (not path.is_relative_to(root.resolve()) or path.stat().st_size!=row['bytes']
                            or digest(path)!=row['sha256']):
                        raise ValueError(f'Changed beneficiary evidence: {name}')
            else:
                validate_files(root)
        elif key!='candidate':validate_files(root)
    read=lambda key:json.loads((roots[key]/'summary.json').read_text())
    arithmetic=read('independent');canonical=read('canonical');census=read('census');reserve=read('reserve')
    if arithmetic['candidate_manifest_sha256']!=digest(roots['candidate']/'manifest.json'):raise ValueError('Changed candidate manifest')
    if census['candidate_history_sha256']!=canonical['candidate_history_sha256']:raise ValueError('ST census is bound to another candidate history')
    if not arithmetic['arithmetic_passed'] or arithmetic['all_factors_checked']!=61 or arithmetic['all_labels_checked']!=6:raise ValueError('Incomplete independent arithmetic')
    unknown=arithmetic['remaining_unknown_connections']
    if canonical['remaining_unproved_connections']!=unknown:raise ValueError('Independent reference counts disagree')
    connections=pd.read_csv(roots['candidate']/'rechecked_identity_references.csv')
    restored=int(connections.new_action_evidence.eq('dated_quote_identity_reference').sum())
    aliases=pd.read_parquet(roots['candidate']/'provider_alias_original_rows.parquet',columns=['security_id','trade_date','qfq_status'])
    row_audit=data/'full-history-audit-20261208-v1/row_audit-v11'
    seeds=pd.read_csv(row_audit/'initial_observation_seeds.csv');seeds.trade_date=pd.to_datetime(seeds.trade_date)
    alias_seed=pd.MultiIndex.from_frame(aliases[['security_id','trade_date']]).isin(pd.MultiIndex.from_frame(seeds[['security_id','trade_date']]))
    alias_unknown=int((aliases.qfq_status.eq('unconfirmed_action_break')&~alias_seed).sum())
    native=json.loads((row_audit/'summary.json').read_text())
    repairs=arithmetic['action_repairs']+restored
    if repairs+alias_unknown+unknown!=native['initial_unconfirmed']:raise ValueError('Unknown-link accounting does not close')
    decisions=census['decisions'];open_census=sum(n for kind,n in decisions.items() if kind not in ['MATCH','OUTSIDE_NATIVE_COVERAGE'])
    linked_open=sum(n for kind,n in census.get('linked_document_fact_state_decisions',{}).items() if kind!='MATCH')
    inventory=dict(internal_missing_sessions=0,source_instruments_absent_native=0,missing_status_rows=0,
        independent_status_census_open_cases=open_census+linked_open+census['unread_or_unverified_documents']+census['no_effective_event_parsed'])
    reserved_gate=dict(files=[],market_data_quality_certified=False,
        operational_quality_checks_passed=reserve['operational_quality_checks_passed'],
        company_action_chain_certified=False,strategy_test_state='SEALED')
    output.mkdir(parents=True)
    for key in [k for k in roots if k not in ['candidate','halts']]:
        folder=output/key;folder.mkdir()
        if key=='prior_bar_review':
            public=read(key)
            for record in public['reported_records']:
                record.pop('artifact',None)
            public.pop('packaged_originals',None)
            public.pop('private_evidence_package',None)
            write(folder/'summary.json',public)
        elif key=='holder_beneficiaries':
            public=read(key)
            public['source_summary_package_label']=public.get('package')
            public['package']=root.name
            public['prior_version_recovery']=json.loads((root/'v2_lineage.json').read_text())
            write(folder/'summary.json',public)
        elif key=='reorganization_holders':
            public=read(key)
            public['source_manifests']={Path(k).name:v for k,v in public['source_manifests'].items()}
            write(folder/'summary.json',public)
        elif key=='reviewed_actual':
            public=read(key);public['source_annotation_hashes']={Path(k).name:v for k,v in public['source_annotation_hashes'].items()}
            public['raw_source_paths_kept_private']=True;write(folder/'summary.json',public)
        else:copy2(roots[key]/'summary.json',folder/'summary.json')
    for year in range(2010,2025):copy2(roots['independent']/f'year-{year}.json',output/'independent'/f'year-{year}.json')
    copies=[('canonical','remaining_unproved_connections.csv','remaining_connections.csv'),
        ('status','transition_certificates.csv','status/transition_certificates.csv'),
        ('status','verified_status_corrections.csv','status/verified_status_corrections.csv'),
        ('census','cases_requiring_review.csv','census/cases_requiring_review.csv'),
        ('census','cancelled_source_versions.csv','census/cancelled_source_versions.csv'),
        ('entitlements','event_decisions.csv','entitlements/event_decisions.csv'),
        ('candidate','applied_bar_repairs.csv','certified_bar_repairs.csv'),
        ('candidate','raw_manifest.json','candidate_raw_manifest.json'),
        ('candidate','manifest.json','candidate_partition_manifest.json'),
        ('candidate','label_coverage.csv','candidate_label_coverage.csv')]
    for key,name,target in copies:copy2(roots[key]/name,output/target)
    for name in ['non_stock_status_originals_excluded.csv','non_effective_notices.csv','existing_status_observations.csv',
        'unavailable_originals_with_alternate_issuer_evidence.csv','no_effective_event_parsed.csv',
        'supplement_implementation_dependencies.csv','undated_notice_retrospective_date_evidence.csv','explicit_exchange_date_adjudications.csv']:
        if (roots['census']/name).exists():copy2(roots['census']/name,output/'census'/name)
    superseded=roots['census']/'superseded_in_document_event_interpretations.csv'
    if superseded.exists():
        pd.read_csv(superseded).drop(columns=['snippet'],errors='ignore').to_csv(output/'census'/superseded.name,index=False)
    for key in ['share_ratios','primary_levels']:
        if key in roots:copy2(roots[key]/'connection_decisions.csv',output/key/'connection_decisions.csv')
    if 'primary_levels' in roots and (roots['primary_levels']/'explicit_reference_price_correction_dependencies.csv').exists():
        copy2(roots['primary_levels']/'explicit_reference_price_correction_dependencies.csv',output/'primary_levels/explicit_reference_price_correction_dependencies.csv')
    extras={}
    holder_rows=pd.read_csv(roots['entitlements']/'event_decisions.csv')
    extras['historical_holder_stock_field_counts']=holder_rows.status.value_counts().to_dict()
    dated=roots['entitlements']/'dated_entitlement_events.csv'
    if dated.exists():
        separate=pd.read_csv(dated,dtype={'trade_date':str})
        if separate.duplicated(['instrument_id','trade_date']).any() or not separate.trade_date.lt('2025-01-01').all():
            raise ValueError('Invalid separate dated holder event')
        cols=['instrument_id','trade_date','event_kind','unambiguous_actual_bonus','holder_record_date',
              'holder_source_article_codes','holder_scope','holder_explicit_gross_cash_receivable_per_share']
        separate[[c for c in cols if c in separate]].to_csv(output/'entitlements/separate_dated_events.csv',index=False)
    if 'holder_beneficiaries' in roots:
        meta=read('holder_beneficiaries')
        rows=pd.read_csv(roots['holder_beneficiaries']/'beneficiary_scope.csv')
        if (rows.duplicated(['instrument_id','candidate_trade_date']).any()
                or len(rows)!=meta['case_count'] or meta['actual_cash_receipt_verified']
                or meta['price_formula_used_for_share_inference']):
            raise ValueError('Beneficiary review count, source scope or receipt changed')
        fields=['instrument_id','candidate_trade_date','company_action_type','action_record_date','ex_date',
                'share_listing_date','source_effective_date','direct_holder_share_status','direct_beneficiary_scope',
                'direct_share_count_in_plan_or_registration','event_date_link_status','source_ids',
                'individual_account_credit_verified','actual_cash_receipt_verified']
        rows[fields].to_csv(output/'holder_beneficiaries/beneficiary_scope.csv',index=False)
        extras['historical_reorganization_beneficiary_scopes_reviewed']=len(rows)
    if 'holder_event_roles' in roots:
        roles=pd.read_csv(roots['holder_event_roles']/'event_roles.csv')
        keys=roles[['instrument_id','target']].rename(columns={'target':'trade_date'})
        cohort=holder_rows[['instrument_id','trade_date']]
        if keys.duplicated().any() or not pd.MultiIndex.from_frame(keys).isin(pd.MultiIndex.from_frame(cohort)).all():
            raise ValueError('Event role review outside historical holder cohort')
        roles[['instrument_id','target','kind','date_sequence','source_ids','account_receipt_proved',
               'zero_original_allocation_admitted']].to_csv(output/'holder_event_roles/event_roles.csv',index=False)
    if 'holder_beneficiaries' in roots and 'holder_event_roles' in roots:
        pending_holders=holder_rows.loc[holder_rows.status.eq('CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS')].copy()
        identity=['instrument_id','trade_date']
        roles=pd.read_csv(output/'holder_event_roles/event_roles.csv').rename(columns={'target':'trade_date'})
        beneficiaries=pd.read_csv(output/'holder_beneficiaries/beneficiary_scope.csv').rename(columns={'candidate_trade_date':'trade_date'})
        pending_holders=pending_holders.merge(roles[identity+['kind','date_sequence']],on=identity,how='left',validate='1:1')
        pending_holders=pending_holders.merge(beneficiaries[identity+['direct_holder_share_status','event_date_link_status']],
            on=identity,how='left',validate='1:1')
        cols=identity+['kind','date_sequence','direct_holder_share_status','event_date_link_status',
            'holder_explicit_gross_cash_receivable_per_share','holder_prior_dated_share_allocation_json','resumption_link_type']
        pending_holders[cols].to_csv(output/'entitlements/open_stock_fields.csv',index=False)
        extras['open_stock_field_cases_with_source_context']=int(pending_holders[cols[2:]].notna().any(axis=1).sum())
    if 'reorganization_holders' in roots:
        meta=read('reorganization_holders')
        if (meta['strategy_test_state']!='SEALED' or meta['factor_or_label_columns_decoded']
                or meta['stock_or_portfolio_returns_computed'] or meta['full_historical_wealth_certified']):
            raise ValueError('Reorganization allocation review exceeded data-only authorization')
        if digest(roots['distributions']/'manifest.json') not in meta['source_manifests'].values():
            raise ValueError('Reorganization allocation review uses another distribution field book')
        rows=pd.read_csv(roots['reorganization_holders']/'reorganization_holder_share_allocation.csv')
        columns=['instrument_id','trade_date','old_holder_new_share_status','allocation_status',
            'reported_total_new_shares','investor_new_share_allocation','creditor_new_share_allocation',
            'actual_cash_receipt_verified','actual_new_shares_registered_to_individual_account_verified']
        rows[columns].to_csv(output/'reorganization_holders'/'share_allocations.csv',index=False)
        extras['issuer_reorganization_holder_share_events']=len(rows)
    if 'holder_registration' in roots:
        confirmed=read('holder_registration')
        if confirmed['allocation_packet_manifest_sha256']!=digest(roots['reorganization_holders']/'manifest.json'):
            raise ValueError('Completed shareholder registration refers to another allocation plan')
        extras['issuer_confirmed_registered_eligible_holder_shares']=confirmed['eligible_holder_registered_shares']
    if 'reference_windows' in roots:
        windows=read('reference_windows');rows=pd.read_csv(roots['reference_windows']/'connection_decisions.csv')
        if (windows['all_passed'] is not True or len(rows)!=windows['connections'] or
            not rows.status.eq('SOURCE_DATED_REFERENCE_WINDOW_PASSED').all() or windows['original_prices_changed'] or
            windows['new_fits'] or windows['new_backtests'] or windows['strategy_test_state']!='SEALED'):
            raise ValueError('Explicit source-date window recheck failed')
        copy2(roots['reference_windows']/'connection_decisions.csv',output/'reference_windows/connection_decisions.csv')
        extras['explicit_reference_event_windows_independently_rechecked']=len(rows)
    if 'named_ohlc' in roots:
        raw=read('named_ohlc')
        if raw['original_prices_changed'] or raw['new_fits'] or raw['new_backtests'] or raw['strategy_outcomes_evaluated']:
            raise ValueError('Named raw-OHLC audit exceeded data-only scope')
        if raw['statuses']!={'EXACT':raw['bar_field_comparisons']} or raw['bar_field_comparisons']!=8*raw['connections']:
            raise ValueError('Named raw-OHLC predecessor/target controls have unresolved fields')
        extras.update(independent_raw_OHLC_control_connections=raw['connections'],
            independent_raw_OHLC_control_fields=raw['bar_field_comparisons'],
            independent_raw_OHLC_audited_candidate_history_sha256=raw['candidate_history_sha256'])
    if 'gap_membership' in roots:
        cohort = read('gap_membership')
        if cohort['source_gaps_sha256'] != digest(output/'remaining_connections.csv') or cohort['daily_membership_certified'] is not False:
            raise ValueError('Gap membership comparison belongs to another price cohort')
        copy2(roots['gap_membership']/'membership_checks.csv', output/'gap_membership/membership_checks.csv')
    if 'rights_listing' in roots:
        followup = read('rights_listing')
        if followup['rights_source_manifest_sha256'] != digest(roots['rights_pricing']/'manifest.json'):
            raise ValueError('Rights listing confirmation refers to a different rights issue packet')
        extras['rights_actual_listing_date_confirmed'] = followup['confirmed_listing_date']
    if reference_packets:
        admitted=pd.read_parquet(roots['candidate']/'reference_repairs.parquet').set_index(['instrument_id','trade_date'])
        public_rows=[];packet_hashes={};source_methods=[]
        folder=output/'historical_reference_certificates';folder.mkdir()
        public_fields=['instrument_id','trade_date','kind','proof_mode','reference_basis','notice_date','source_publication_year',
            'official_report_catalog_id','official_archive_url','official_archive_sha256','official_source_page_sha256',
            'target_ohlc_matches_official_and_independent','original_quoted_value_unchanged','previous_actual_bar_preserved',
            'prior_source_conflict','previous_quote_certified_by_official_archive','official_predecessor_comparison',
            'holder_share_ratio_must_not_be_inferred_from_reference',
            'source_issue_date','printed_close','printed_pct','unique_reference_cent_count','derived_reference_tick',
            'source_table_exchange_attribution_verified','target_raw_quote_unchanged',
            'newspaper_compiled_from_exchange_daily_data','second_paper_quote_verified','second_paper_st_section_exchange_attribution_verified',
            'source_table_trade_date','second_paper_pdf_url','second_paper_pdf_sha256','second_paper_text_sha256','source_extraction_method',
            'source_market_page_url','source_bulletin_facsimile_url','source_bulletin_original_url','source_bulletin_sha256','source_bulletin_explicit_change_not_deviation',
            'quote_sha256','pdf_sha256','text_sha256','source_pdf_sha256','source_text_sha256','pdf_url','official_source_url','article_code',
            'supplement_article','supplement_pdf_sha256','supplement_text_sha256','supplement_notice_date',
            'exact_legal_identity_and_plan_bridge_verified','all_pricing_terms_source_bound',
            'declared_virtual_pricing_distinct_from_holder_terms','professional_application_is_not_exchange_approval',
            'source_cash_ex_date','explicit_nonadjusting_reform_verified','cash_and_reform_are_distinct_dated_events',
            'no_adjustment_does_not_mean_zero_holder_shares','supplement_original_format',
            'source_event_window_verified','source_action_window_dates','previous_actual_date','calendar_fieldbook_manifest_sha256',
            'all_plan_parameters_explicit','zero_legs_from_complete_scheme','source_holder_scope','actual_holder_settlement_not_proved',
            'actual_rights_reference_scope_verified','holder_subscription_not_inferred','cash_dividend_not_inferred',
            'original_fact_publication_date','original_article_code','original_pdf_sha256','correction_article_code','correction_pdf_sha256',
            'explicit_title_only_correction_verified','whole_remaining_body_identical','original_cancelled_version_not_controlling',
            'validation_availability','formal_trading_admission',
            'physical_entitlement_certified','contemporaneous_download_receipt_proved']
        for packet in reference_packets:
            validate_files(packet);meta=json.loads((packet/'summary.json').read_text())
            sina=meta.get('quote_provider')=='sina'
            source_methods.append(dict(source_packet=packet.name,quote_provider=meta.get('quote_provider','see_pinned_source_receipts'),
                reference_scope=meta['scope'],reference_proof_is_separate_from_raw_OHLC=sina,
                independent_Sina_ex_reference_claimed=False,independent_Sina_reported_percentage_claimed=False,
                physical_entitlements_certified=False,contemporaneous_download_receipt_proved=False))
            if any(meta.get(k) is not False for k in ['original_prices_changed','physical_entitlements_certified','formal_trading_admission']):
                raise ValueError('Historical quotation certificate exceeded reference-only scope')
            rows=pd.read_parquet(packet/'additional_reference_repairs.parquet')
            if len(rows)!=meta['certified']:raise ValueError('Historical certificate packet count changed')
            for row in rows.itertuples(index=False):
                final=admitted.loc[(row.instrument_id,row.trade_date)]
                if any(final[k]!=getattr(row,k) for k in ['kind','proof_mode','old_pre_close','new_pre_close','old_pct_chg','new_pct_chg']):
                    raise ValueError('Published certificate differs from materialized candidate proof')
            sse_rows = rows.loc[rows.proof_mode.eq(sse_daily_reference.MODE)]
            for item in sse_rows.to_dict('records'):
                sse_daily_reference.validate(item,native=True)
            fields = public_fields + (sse_daily_reference.PUBLIC_FIELDS if len(sse_rows) else [])
            public_rows.append(rows[[c for c in fields if c in rows]].assign(source_packet=packet.name))
            copy2(packet/'summary.json',folder/f'{packet.name}.json');packet_hashes[packet.name]=digest(packet/'manifest.json')
        ledger=pd.concat(public_rows,ignore_index=True)
        if ledger.duplicated(['instrument_id','trade_date']).any() or len(ledger)!=arithmetic['action_repairs']-native['validated_repairs']:
            raise ValueError('Additional historical certificates do not close the repair count')
        if 'prior_source_conflict' in ledger:
            conflicts = ledger.loc[ledger.prior_source_conflict.eq(True), ['instrument_id','previous_actual_date','trade_date']]
            conflicts.to_csv(folder/'unresolved_prior_bars.csv',index=False)
            inventory['unresolved_prior_bar_source_conflicts'] = len(conflicts)
            extras.update(unresolved_prior_bar_source_conflicts=len(conflicts))
        ledger.to_csv(folder/'reference_only_certificates.csv',index=False)
        write(folder/'source_manifest_hashes.json',packet_hashes)
        write(folder/'source_methods.json',source_methods)
        extras.update(additional_historical_reference_certificates=len(ledger),historical_certificate_scope='quotation_reference_only_not_holder_wealth')
    if 'official_status_dates' in roots:
        copy2(roots['official_status_dates']/'official_effective_date_adjudications.csv',output/'official_status_dates/official_effective_date_adjudications.csv')
        official=pd.read_csv(roots['official_status_dates']/'official_effective_date_adjudications.csv')
        columns=official.loc[official.source_table.isin(['full_warning_withdrawal','delisting_risk_warning_implementation'])]
        extras['ST_cases_adjudicated_by_explicit_exchange_effective_date']=census.get('explicit_exchange_date_cases_adjudicated',0)
        extras['ST_cases_adjudicated_by_historical_rule_and_explicit_issuer_schedule']=census.get('historical_rule_date_cases_adjudicated',0)
        extras['ST_cases_adjudicated_by_later_issuer_and_original_schedule']=census.get('later_issuer_date_cases_adjudicated',0)
        extras['ST_source_date_cases_adjudicated']=census.get('source_date_cases_adjudicated',census.get('explicit_exchange_date_cases_adjudicated',0))
        extras['ST_cases_adjudicated_by_explicit_exchange_implementation_column']=len(columns[['instrument_id','original_declared_effective_date']].drop_duplicates())
    if 'official_name_changes' in roots:
        copy2(roots['official_name_changes']/'official_name_changes.csv',output/'official_name_changes/official_name_changes.csv')
        extras['independent_official_ST_name_dates_corroborated']=read('official_name_changes')['records']
    if 'distributions' in roots:
        dist=read('distributions');d=pd.read_csv(roots['distributions']/'connection_decisions.csv')
        if len(d)!=read('actions')['nonidentity_reference_connections']:raise ValueError('Corporate-action cohort differs')
        if dist['strategy_test_state']!='SEALED' or dist['stock_or_portfolio_returns_computed'] or dist['new_fits'] or dist['new_backtests']:raise ValueError('Company-action QA exceeded authorization')
        pricing=read('pricing');p=pd.read_csv(roots['pricing']/'connection_decisions.csv')
        if pricing['source_reconciled_manifest_sha256']!=digest(roots['distributions']/'manifest.json'):raise ValueError('Pricing audit uses another field cohort')
        merged=d.merge(p[['instrument_id','trade_date','status']].rename(columns={'status':'primary_pricing_status'}),on=['instrument_id','trade_date'],how='left',validate='one_to_one')
        matched=merged.status.eq('CROSS_CHECKED_TERMS_EXPLAIN_REFERENCE')|merged.primary_pricing_status.eq('PRIMARY_PRICING_CLAUSE_EXPLAINS_REFERENCE')
        special_matches=0
        for key,success in [('nonordinary_pricing','PRIMARY_SCALAR_REFERENCE_MATCHES_NATIVE_QUOTE'),
                            ('rights_pricing','RIGHTS_ONLY_REFERENCE_FORMULA_MATCHES_NATIVE')]:
            if key not in roots:continue
            meta=read(key);special=pd.read_csv(roots[key]/'connection_decisions.csv')
            if digest(roots['distributions']/'manifest.json') not in meta['source_manifests'].values():raise ValueError('Special reference audit uses another field book')
            if meta['new_fits'] or meta['new_backtests'] or meta['stock_or_portfolio_returns_computed'] or meta['factor_or_label_columns_decoded'] or meta['strategy_test_state']!='SEALED':raise ValueError('Special reference audit crossed authorization')
            if special.duplicated(['instrument_id','trade_date']).any():raise ValueError('Duplicate special reference keys')
            special_keys=pd.MultiIndex.from_frame(special[['instrument_id','trade_date']])
            cohort_keys=pd.MultiIndex.from_frame(merged[['instrument_id','trade_date']])
            if not special_keys.isin(cohort_keys).all():raise ValueError('Special reference outside action cohort')
            passed_keys=pd.MultiIndex.from_frame(special.loc[special.status.eq(success),['instrument_id','trade_date']])
            passed=pd.Series(cohort_keys.isin(passed_keys),index=merged.index)
            if (passed&matched).any():raise ValueError('Special reference certificate overlaps an already explained key')
            special_matches+=int(passed.sum());matched|=passed
            # Only decisions/source IDs are public, never reserved raw quotes.
            public_columns=['instrument_id','trade_date','event_type','status','source_articles','source_result_article','source_offer_article',
                'actual_holder_cash_or_shares_inferred','holder_subscription_not_inferred','cash_dividend_not_inferred',
                'raw_quote_overridden','original_prices_changed','full_physical_account_admission']
            special[[c for c in public_columns if c in special]].to_csv(output/key/'connection_decisions.csv',index=False)
        fields=d.status.eq('SOURCE_FIELDS_OR_DATES_REQUIRE_REVIEW');reviewed=pd.read_csv(roots['reviewed_actual']/'reviewed_actual_fields.csv')
        if reviewed.duplicated(['instrument_id','ex_date']).any():raise ValueError('Repeated primary actual-field keys')
        reviewed_keys=pd.MultiIndex.from_frame(reviewed[['instrument_id','ex_date']].rename(columns={'ex_date':'trade_date'}))
        covered=pd.MultiIndex.from_frame(d[['instrument_id','trade_date']]).isin(reviewed_keys)
        if covered.sum()!=len(reviewed):raise ValueError('Primary review did not correspond to inventory keys')
        primary_applied=dist.get('primary_reviewed_events')==len(reviewed)
        if primary_applied and fields.loc[covered].any():raise ValueError('Reviewed primary fields remained unresolved')
        added=dist['primary_reviews_resolving_incomplete_fields'] if primary_applied else int((fields&covered).sum())
        pending=merged.loc[~matched,['instrument_id','trade_date','status','primary_pricing_status','full_physical_account_admission','reference_override_admitted']]
        pending.to_csv(output/'distributions'/'reference_cases_requiring_review.csv',index=False)
        pd.DataFrame(read('distributions')['event_statuses'].items(),columns=['status','events']).to_csv(output/'distributions'/'event_status_counts.csv',index=False)
        pending_fields=d.loc[fields if primary_applied else fields&~covered,['instrument_id','trade_date','status']]
        pending_fields.to_csv(output/'distributions'/'actual_field_cases_requiring_review.csv',index=False)
        volume=read('volume_format');v=pd.read_csv(roots['volume_format']/'format_decisions.csv')
        if v.automatic_bar_override.any() or volume['candidate_changed']:raise ValueError('Rounded independent volumes replaced exact native data')
        copy2(roots['volume_format']/'format_decisions.csv',output/'volume_format'/'format_decisions.csv')
        extras.update(dict(reserved_distribution_events_checked=dist['events'],reserved_distribution_events_crosschecked_complete=dist['event_statuses'].get('CROSS_CHECKED_COMPLETE_DATED_FIELDS',0),
            reserved_connections_explained_by_actual_terms=int(d.status.eq('CROSS_CHECKED_TERMS_EXPLAIN_REFERENCE').sum()),
            reserved_connections_explained_by_distinct_primary_pricing_terms=int(p.status.eq('PRIMARY_PRICING_CLAUSE_EXPLAINS_REFERENCE').sum()),
            reserved_connections_explained_by_nonordinary_primary_pricing=special_matches,
            reserved_reference_connections_still_requiring_review=int((~matched).sum()),reserved_actual_field_cases_before_primary_review=len(pending_fields)+added,
            reviewed_primary_actual_distribution_cases=len(reviewed),reserved_actual_field_cases_after_primary_review=len(pending_fields),
            reviewed_primary_actual_distribution_additional_cases=added,reviewed_primary_fields_applied_to_book=primary_applied,
            reserved_no_action_record_not_zero_proof=int(d.status.eq('NO_ACTION_RECORD_NOT_ZERO_PROOF').sum()),
            reserved_volume_formats_independently_resolved=int(v.status.eq('UNIQUE_UNIT_AND_WHOLE_LOT_QUANTIZATION_VERIFIED').sum()),
            reserved_company_action_chain_certified=dist['full_physical_account_admission']))
        reserved_gate['observed_reference_quote_checks_passed']=(len(merged)>0 and bool(matched.all()))
        reserved_gate['company_action_chain_certified']=dist['full_physical_account_admission']
        reserved_gate['market_data_quality_certified']=all(reserved_gate[k] is True for k in
            ['operational_quality_checks_passed','observed_reference_quote_checks_passed','company_action_chain_certified'])
    gate=full_history_decision(arithmetic,inventory,reserved_gate)
    copytree(roots['candidate']/'status_proofs',output/'status_proofs',ignore=lambda path,names:[n for n in names if n.endswith('.html') or n=='manifest.json'])
    (output/'reserved_halts').mkdir()
    for name in ['summary.json','verified_halt_intervals.csv','verified_halt_days.csv']:
        copy2(roots['halts']/name,output/'reserved_halts'/name)
    remaining=pd.read_csv(output/'remaining_connections.csv');remaining['year']=remaining.trade_date.str[:4].astype(int)
    remaining.groupby('year').size().rename('rows').reset_index().to_csv(output/'unresolved_by_year.csv',index=False)
    summary=dict(bundle_schema_version=5 if 'distributions' in roots else 4,scope='full_local_history_data_quality_progress',first=native['first'],last=native['last'],
        original_native_rows=canonical['original_rows_preserved_exactly'],history_rows=arithmetic['rows'],
        provider_alias_original_rows_archived=canonical['original_provider_alias_rows_archived'],
        calendar_only_rows=arithmetic['calendar_only_rows'],daily_factor_label_rows=arithmetic['daily_rows'],
        initial_unknown_connections=native['initial_unconfirmed'],validated_repairs=repairs,remaining_unknown_connections=unknown,
        unknown_links_archived_as_proved_duplicate_identities=alias_unknown,
        repaired_reference_records=arithmetic['action_repairs'],links_resolved_by_restored_preceding_quotes=restored,
        first_observation_flags_corrected=native['initial_observations_misclassified_as_actions'],
        verified_halt_sessions=arithmetic['calendar_only_rows'],internal_missing_sessions=0,
        reconstructed_status_rows=arithmetic['reconstructed_status_rows'],missing_historical_st_status_rows=0,
        certified_changed_bars=canonical['certified_changed_bars'],restored_traded_rows=canonical['restored_traded_rows'],
        native_ST_transitions_reviewed=read('status')['native_transitions'],native_ST_transitions_unproved=read('status')['unproved_transitions'],
        independent_ST_date_or_state_cases_open=open_census,independent_ST_unparsed_documents=census['no_effective_event_parsed'],
        independent_ST_linked_fact_cases_open=linked_open,
        reserved_market_quality_scope='isolated OHLCV/status/calendar QA only; corporate-action chain still unproved',
        reserved_missing_days_proved=read('halts')['verified_missing_sessions'],reserved_ST_original_nulls_reconstructed=135080,
        reserved_corporate_action_connections=read('actions')['nonidentity_reference_connections'],
        all_native_factors_rebuilt_and_checked=61,all_native_label_columns_rebuilt_and_checked=6,arithmetic_passed=True,
        complete_global_history_sealed=gate['complete_global_history_sealed'],pre2025_history_complete=gate['pre2025_history_complete'],
        candidate_promoted_to_active_research=False,current_strategy_results_reused_for_candidate=False,
        physical_entitlements_certified=False,financial_pit_proved=False,formal_trading_admission=False,
        new_fits=0,new_backtests=0,reserved_strategy_outcomes_evaluated=0,reserved_factor_or_label_columns_decoded=0,test_data_remain_sealed=True,
        isolated_reserved_market_QA_authorized=True,originals_overwritten=False)
    summary.update(extras)
    write(output/'summary.json',summary);write(output/'acceptance_inputs.json',dict(arithmetic=arithmetic,inventory=inventory,reserved=reserved_gate))
    write(output/'decision.json',gate)
    # Store relocatable paths and digests for replay from an authorized local evidence archive.
    if all(p.resolve().is_relative_to(data.resolve()) for p in [*roots.values(), *reference_packets]):
        def recipe_entry(p):
            return dict(directory=str(p.resolve().relative_to(data.resolve())), manifest_sha256=digest(p/'manifest.json'))
        write(output/'replay_inputs.json', dict(roots={key:recipe_entry(p) for key,p in roots.items()},
            reference_packets=[recipe_entry(p) for p in reference_packets]))
    write(output/'manifest.json',dict(bundle_schema_version=summary['bundle_schema_version'],source_manifests={key:digest(root/'manifest.json') for key,root in roots.items()},
        historical_reference_packet_manifests={p.name:digest(p/'manifest.json') for p in reference_packets},
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in sorted(output.rglob('*')) if p.is_file()}))
    if activate:
        path=ENHANCEMENT/'config/research-stage.json';stage=json.loads(path.read_text())
        if stage['test_access_authorized'] or not stage['test_data_remain_sealed']:raise ValueError('Strategy test gate changed')
        stage.update(full_history_evidence_bundle=str(output.relative_to(ENHANCEMENT.parent)),full_history_evidence_sha256=digest(output/'manifest.json'),
            complete_global_history_sealed=False,full_history_candidate_promoted=False,isolated_market_QA_authorized=True)
        write(path,stage)
    print('Public QA progress exported;',unknown,'reference connections and',open_census,'independent ST cases remain open',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--activate',action='store_true')
    names=['candidate','canonical','independent','status','census','actions','distributions','pricing','volume-format','reviewed-actual','entitlements','share-ratios','primary-levels','nonordinary-pricing','rights-pricing','official-status-dates','official-name-changes','named-ohlc','reference-windows','rights-listing','gap-membership','reorganization-holders','holder-registration','prior-bar-review','holder-event-roles','holder-beneficiaries']
    for name in names:p.add_argument('--'+name,type=Path)
    p.add_argument('--historical-reference-packet',type=Path,action='append',default=[])
    p.add_argument('--from-recipe',type=Path)
    a=p.parse_args();overrides={k.replace('-','_'):getattr(a,k.replace('-','_')) for k in names if getattr(a,k.replace('-','_')) is not None}
    packets=a.historical_reference_packet
    if a.from_recipe:
        if overrides or packets:
            p.error('Use the recorded recipe alone or specify independent inputs')
        recipe=json.loads(a.from_recipe.read_text())
        data=(ENHANCEMENT/'data').resolve()
        def verified(entry):
            folder=(data/entry['directory']).resolve()
            if not folder.is_relative_to(data) or digest(folder/'manifest.json')!=entry['manifest_sha256']:
                raise ValueError('Recorded private input missing or changed')
            return folder
        overrides={key:verified(entry) for key,entry in recipe['roots'].items()}
        packets=[verified(entry) for entry in recipe['reference_packets']]
    run(a.output,a.activate,overrides,packets)
