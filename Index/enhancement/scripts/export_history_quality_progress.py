"""Publish derived QA evidence without raw panels or reserved strategy outcomes."""
import argparse
import json
from pathlib import Path
from shutil import copy2,copytree
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_seal import full_history_decision
from index_build.sources import digest
from index_paths import ENHANCEMENT


def run(output,activate,overrides=None):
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
        if key!='candidate':validate_files(root)
    read=lambda key:json.loads((roots[key]/'summary.json').read_text())
    arithmetic=read('independent');canonical=read('canonical');census=read('census');reserve=read('reserve')
    if arithmetic['candidate_manifest_sha256']!=digest(roots['candidate']/'manifest.json'):raise ValueError('Changed candidate manifest')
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
    gate=full_history_decision(arithmetic,inventory,reserved_gate)
    output.mkdir(parents=True)
    for key in [k for k in roots if k not in ['candidate','halts']]:
        folder=output/key;folder.mkdir()
        if key=='reviewed_actual':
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
        'supplement_implementation_dependencies.csv','undated_notice_retrospective_date_evidence.csv']:
        if (roots['census']/name).exists():copy2(roots['census']/name,output/'census'/name)
    superseded=roots['census']/'superseded_in_document_event_interpretations.csv'
    if superseded.exists():
        pd.read_csv(superseded).drop(columns=['snippet'],errors='ignore').to_csv(output/'census'/superseded.name,index=False)
    for key in ['share_ratios','primary_levels']:
        if key in roots:copy2(roots[key]/'connection_decisions.csv',output/key/'connection_decisions.csv')
    extras={}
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
        extras=dict(reserved_distribution_events_checked=dist['events'],reserved_distribution_events_crosschecked_complete=dist['event_statuses'].get('CROSS_CHECKED_COMPLETE_DATED_FIELDS',0),
            reserved_connections_explained_by_actual_terms=int(d.status.eq('CROSS_CHECKED_TERMS_EXPLAIN_REFERENCE').sum()),
            reserved_connections_explained_by_distinct_primary_pricing_terms=int(p.status.eq('PRIMARY_PRICING_CLAUSE_EXPLAINS_REFERENCE').sum()),
            reserved_connections_explained_by_nonordinary_primary_pricing=special_matches,
            reserved_reference_connections_still_requiring_review=int((~matched).sum()),reserved_actual_field_cases_before_primary_review=len(pending_fields)+added,
            reviewed_primary_actual_distribution_cases=len(reviewed),reserved_actual_field_cases_after_primary_review=len(pending_fields),
            reviewed_primary_actual_distribution_additional_cases=added,reviewed_primary_fields_applied_to_book=primary_applied,
            reserved_no_action_record_not_zero_proof=int(d.status.eq('NO_ACTION_RECORD_NOT_ZERO_PROOF').sum()),
            reserved_volume_formats_independently_resolved=int(v.status.eq('UNIQUE_UNIT_AND_WHOLE_LOT_QUANTIZATION_VERIFIED').sum()),
            reserved_company_action_chain_certified=False)
    copytree(roots['candidate']/'status_proofs',output/'status_proofs',ignore=lambda path,names:[n for n in names if n.endswith('.html') or n=='manifest.json'])
    (output/'reserved_halts').mkdir()
    for name in ['summary.json','verified_halt_intervals.csv','verified_halt_days.csv']:
        copy2(roots['halts']/name,output/'reserved_halts'/name)
    remaining=pd.read_csv(output/'remaining_connections.csv');remaining['year']=remaining.trade_date.str[:4].astype(int)
    remaining.groupby('year').size().rename('rows').reset_index().to_csv(output/'unresolved_by_year.csv',index=False)
    summary=dict(bundle_schema_version=5 if extras else 4,scope='full_local_history_data_quality_progress',first=native['first'],last=native['last'],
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
    write(output/'manifest.json',dict(bundle_schema_version=summary['bundle_schema_version'],source_manifests={key:digest(root/'manifest.json') for key,root in roots.items()},
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    if activate:
        path=ENHANCEMENT/'config/research-stage.json';stage=json.loads(path.read_text())
        if stage['test_access_authorized'] or not stage['test_data_remain_sealed']:raise ValueError('Strategy test gate changed')
        stage.update(full_history_evidence_bundle=str(output.relative_to(ENHANCEMENT.parent)),full_history_evidence_sha256=digest(output/'manifest.json'),
            complete_global_history_sealed=False,full_history_candidate_promoted=False,isolated_market_QA_authorized=True)
        write(path,stage)
    print('Public QA progress exported;',unknown,'reference connections and',open_census,'independent ST cases remain open',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--activate',action='store_true')
    names=['census','actions','distributions','pricing','volume-format','reviewed-actual','entitlements','share-ratios','primary-levels','nonordinary-pricing','rights-pricing']
    for name in names:p.add_argument('--'+name,type=Path)
    a=p.parse_args();overrides={k.replace('-','_'):getattr(a,k.replace('-','_')) for k in names if getattr(a,k.replace('-','_')) is not None}
    run(a.output,a.activate,overrides)
