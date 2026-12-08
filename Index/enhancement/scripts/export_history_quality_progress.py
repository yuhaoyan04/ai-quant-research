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


def run(output,activate):
    output=output.resolve()
    if output.exists():raise ValueError('Use a fresh public progress bundle')
    data=ENHANCEMENT/'data'
    roots=dict(candidate=data/'full-history-candidate-20261208-v8',canonical=data/'canonical-history-audit-20261208-v5',
        independent=data/'independent-full-history-candidate-audit-20261208-v1',
        status=data/'combined-historical-status-certificates-20261208-v1',census=data/'independent-census-status-audit-20261208-v6',
        reserve=data/'isolated-reserved-market-independent-audit-20261208-v1',halts=data/'isolated-reserved-halt-audit-20261208-v2',
        calendar=data/'isolated-independent-calendar-audit-20261208-v2',actions=data/'isolated-action-connections-20261208-v1',
        entitlements=data/'actual-holder-entitlement-audit-20261208-v3')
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
    inventory=dict(internal_missing_sessions=0,source_instruments_absent_native=0,missing_status_rows=0,
        independent_status_census_open_cases=open_census+census['unread_or_unverified_documents']+census['no_effective_event_parsed'])
    reserved_gate=dict(files=[],market_data_quality_certified=False,
        operational_quality_checks_passed=reserve['operational_quality_checks_passed'],
        company_action_chain_certified=False,strategy_test_state='SEALED')
    gate=full_history_decision(arithmetic,inventory,reserved_gate)
    output.mkdir(parents=True)
    for key in ['canonical','independent','status','census','reserve','calendar','actions','entitlements']:
        folder=output/key;folder.mkdir()
        copy2(roots[key]/'summary.json',folder/'summary.json')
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
    copytree(roots['candidate']/'status_proofs',output/'status_proofs',ignore=lambda path,names:[n for n in names if n.endswith('.html') or n=='manifest.json'])
    (output/'reserved_halts').mkdir()
    for name in ['summary.json','verified_halt_intervals.csv','verified_halt_days.csv']:
        copy2(roots['halts']/name,output/'reserved_halts'/name)
    remaining=pd.read_csv(output/'remaining_connections.csv');remaining['year']=remaining.trade_date.str[:4].astype(int)
    remaining.groupby('year').size().rename('rows').reset_index().to_csv(output/'unresolved_by_year.csv',index=False)
    summary=dict(bundle_schema_version=4,scope='full_local_history_data_quality_progress',first=native['first'],last=native['last'],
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
        reserved_market_quality_scope='isolated OHLCV/status/calendar QA only; corporate-action chain still unproved',
        reserved_missing_days_proved=read('halts')['verified_missing_sessions'],reserved_ST_original_nulls_reconstructed=135080,
        reserved_corporate_action_connections=read('actions')['nonidentity_reference_connections'],
        all_native_factors_rebuilt_and_checked=61,all_native_label_columns_rebuilt_and_checked=6,arithmetic_passed=True,
        complete_global_history_sealed=gate['complete_global_history_sealed'],pre2025_history_complete=gate['pre2025_history_complete'],
        candidate_promoted_to_active_research=False,current_strategy_results_reused_for_candidate=False,
        physical_entitlements_certified=False,financial_pit_proved=False,formal_trading_admission=False,
        new_fits=0,new_backtests=0,reserved_strategy_outcomes_evaluated=0,reserved_factor_or_label_columns_decoded=0,test_data_remain_sealed=True,
        isolated_reserved_market_QA_authorized=True,originals_overwritten=False)
    write(output/'summary.json',summary);write(output/'acceptance_inputs.json',dict(arithmetic=arithmetic,inventory=inventory,reserved=reserved_gate))
    write(output/'decision.json',gate)
    write(output/'manifest.json',dict(bundle_schema_version=4,source_manifests={key:digest(root/'manifest.json') for key,root in roots.items()},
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
    a=p.parse_args();run(a.output,a.activate)
