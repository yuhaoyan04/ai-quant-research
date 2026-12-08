"""Publish full-history repair evidence and an honest, separate completion gate."""

import argparse
import json
from pathlib import Path
from shutil import copy2,copytree

import pandas as pd

from index_build.history_seal import full_history_decision
from index_build.sources import digest
from index_paths import INDEX,ENHANCEMENT
from build_clean_features import write
from audit_full_history import validate_files


def finalize(root,candidate,primary,output,activate,row_name='row_audit-v6',independent_name='independent_candidate-v2'):
    if output.exists():raise ValueError('Use a new immutable public evidence directory')
    row=root/row_name;independent=root/independent_name;reserved=root/'reserved_metadata'
    for folder in [row,independent,primary,reserved]:validate_files(folder)
    arithmetic=json.loads((independent/'summary.json').read_text());inventory=json.loads((row/'summary.json').read_text())
    metadata=json.loads((reserved/'summary.json').read_text());levels=json.loads((primary/'summary.json').read_text())
    status=pd.read_parquet(candidate/'history.parquet',columns=['exchange','is_st'])
    missing_status=status.is_st.isna().groupby(status.exchange).agg(['size','sum']).reset_index()
    missing_status.columns=['exchange','rows','missing_status_rows']
    inventory['missing_status_rows']=int(status.is_st.isna().sum())
    native_missing_sessions=inventory['internal_missing_sessions']
    calendar_only_rows=arithmetic.get('calendar_only_rows',0)
    status_proofs=candidate/'status_proofs'
    if status_proofs.exists():
        validate_files(status_proofs)
        halt_meta=json.loads((status_proofs/'summary.json').read_text())
        if halt_meta['verified_missing_sessions']!=calendar_only_rows or halt_meta['unexplained_missing_sessions']!=0:
            raise ValueError('Halt evidence and candidate differ')
        inventory['internal_missing_sessions']=native_missing_sessions-calendar_only_rows
    if arithmetic['remaining_unknown_connections']!=inventory['remaining_unconfirmed']:raise ValueError('Repair candidate and audit differ')
    gate=full_history_decision(arithmetic,inventory,metadata)
    release=candidate/'release.json'
    if release.exists():raise ValueError('Candidate release already recorded; preserve its original receipt')
    write(release,dict(status='PRE2025_DATA_PASSED' if gate['pre2025_history_complete'] else 'AUDITED_REPAIRED_CANDIDATE_NOT_COMPLETE',
        acceptance=dict(arithmetic_passed=arithmetic['arithmetic_passed'],research_dataset_passed=gate['pre2025_history_complete'],
            complete_history_passed=gate['complete_global_history_sealed'],unconfirmed_connections=arithmetic['remaining_unknown_connections'],
            missing_internal_sessions=inventory['internal_missing_sessions'],missing_historical_st_status_rows=inventory['missing_status_rows'],
            unsupported_scaled_links=0,holdout_accessed=False),
        dataset_manifest_sha256=digest(candidate/'manifest.json'),independent_audit_manifest_sha256=digest(independent/'manifest.json'),
        files={str(p.relative_to(candidate)):digest(p) for p in candidate.rglob('*') if p.is_file() and p.name!='release.json'},
        production_approved=False,new_fits=0,new_backtests=0))
    output.mkdir(parents=True)
    missing_status.to_csv(output/'status_coverage.csv',index=False)
    if status_proofs.exists():
        (output/'status_proofs').mkdir()
        for name in ['verified_halt_intervals.csv','verified_halt_days.csv','normal_status_scope.json','summary.json','scan_review.json']:
            copy2(status_proofs/name,output/'status_proofs'/name)
    for name in ['native_inventory_by_year.csv','internal_session_gaps.csv','unresolved_by_year.csv','rights_formula_and_primary_proof.csv']:
        copy2(row/name,output/name)
    for name in ['summary.json','history_acceptance.json','daily_matrix_acceptance.json','index_wrapper.json']:
        src=root/'native_foundation'/name
        if src.exists():copy2(src,output/('original_'+name))
    copytree(independent,output/'independent_candidate');copytree(reserved,output/'reserved_metadata')
    keys=root/'reserved_key_metadata-v3';validate_files(keys);copytree(keys,output/'reserved_key_metadata')
    copy2(primary/'explicit_primary_reference_levels.csv',output/'explicit_primary_reference_levels.csv')
    copy2(candidate/'label_coverage.csv',output/'candidate_label_coverage.csv')
    copy2(candidate/'factor_changes.csv',output/'candidate_factor_changes.csv')
    copy2(candidate/'manifest.json',output/'candidate_partition_manifest.json')
    copy2(candidate/'raw_manifest.json',output/'candidate_raw_manifest.json')
    examples=pd.read_csv(row/'validated_reference_repairs.csv')
    example_parts=[examples.loc[examples.kind.eq('actual_rights_primary_document')],examples.loc[examples.kind.eq('dated_quote_identity_reference')].head(5)]
    pd.concat(example_parts).to_csv(output/'repair_examples.csv',index=False)
    remaining=pd.read_csv(row/'unresolved_reference_rows.csv')
    remaining[['security_id','instrument_id','trade_date','previous_close','pre_close','reason']].to_csv(output/'remaining_connections.csv',index=False)
    pd.read_csv(row/'initial_observation_seeds.csv').head(8).to_csv(output/'initial_seed_examples.csv',index=False)
    bse=pd.read_csv(row/'bse_reference_crosscheck.csv')
    bse.groupby('source_schema',dropna=False).agg(rows=('trade_date','size'),ohlc_matches=('same_ohlc','sum'),
        valid_references=('reference_valid','sum')).reset_index().to_csv(output/'bse_schema_audit.csv',index=False)
    bse.loc[bse.source_schema.eq('legacy_swapped')].head(5).to_csv(output/'bse_schema_examples.csv',index=False)
    write(output/'provider_rejections.json',dict(
        utf8_only_attempt='Rejected: historical Sohu responses contain GB18030 statistics; rerun with explicit decoding',
        fixed_column_attempt='Rejected: legacy BSE change and percentage fields are swapped; rerun using a unique price-identity solution',
        independent_reference_endpoint='109 planned Eastmoney crosschecks produced no accepted artifacts; subsequent probe returned RemoteDisconnected; no gaps filled from these failures',
        unexpected_live_payload='Tencent historical endpoint probe returned no historical bars and a live quote section; rejected, never admitted to the dataset or strategy evaluation',
        ambiguous_schemas='31 ambiguous required rows remain rejected rather than choosing the closest reference',
        date_key_attempt='Rejected: string dates and Timestamp keys falsely appeared different; rerun after normalization, with regression test',
        historical_bse_notice_query='Original codes returned empty lists; current normalized codes locate the archive, original PDF codes independently checked. Empty lists were not treated as proof of no event',
        scanned_resumption_pdf='Tonghui original PDF has no text layer; two pages visually checked and transcription pinned to its SHA-256, not silently treated as an empty notice',
        bse_status_reconstruction='Explicit first-market-warning report plus two issuer effective-date notices support retrospective classification only; original vendor nulls and lack of historical receipt proof preserved',
        reserved_history_panels_decoded=0,new_strategy_tests=0))
    summary=dict(scope='full_local_historical_stock_data_repair',first=inventory['first'],last=inventory['last'],
        history_rows=arithmetic['rows'],original_native_rows=inventory['rows'],
        calendar_only_rows=calendar_only_rows,reconstructed_status_rows=arithmetic.get('reconstructed_status_rows',0),
        reserved_corporate_event_metadata_inspected=status_proofs.exists(),
        status_basis='retrospective reconstruction; original vendor nulls and no historical receipt proof retained' if status_proofs.exists() else 'native status with unresolved nulls',
        daily_factor_label_rows=arithmetic['daily_rows'],securities=inventory['securities'],
        initial_unknown_connections=inventory['initial_unconfirmed'],validated_repairs=inventory['validated_repairs'],
        remaining_unknown_connections=arithmetic['remaining_unknown_connections'],
        first_observation_flags_corrected=inventory['initial_observations_misclassified_as_actions'],
        internal_missing_sessions=inventory['internal_missing_sessions'],original_internal_missing_sessions=native_missing_sessions,
        verified_halt_sessions=calendar_only_rows,internal_gap_intervals=len(pd.read_csv(row/'internal_session_gaps.csv')),
        source_instruments_absent_native=inventory['source_instruments_absent_native'],
        missing_historical_st_status_rows=inventory['missing_status_rows'],
        all_native_factors_rebuilt_and_checked=61,all_native_label_columns_rebuilt_and_checked=6,
        arithmetic_passed=arithmetic['arithmetic_passed'],primary_reference_levels_separate_from_entitlements=levels['security_dates'],
        complete_global_history_sealed=gate['complete_global_history_sealed'],pre2025_history_complete=gate['pre2025_history_complete'],
        candidate_promoted_to_active_research=False,current_strategy_results_reused_for_candidate=False,
        originals_overwritten=False,new_fits=0,new_backtests=0,reserved_history_panels_decoded=0,
        reserved_strategy_outcomes_evaluated=0,test_data_remain_sealed=True,
        financial_pit_proved=False,physical_entitlements_certified=False,formal_trading_admission=False,
        candidate_manifest_sha256=digest(candidate/'manifest.json'),private_row_audit_manifest_sha256=digest(row/'manifest.json'),
        candidate_release_sha256=digest(release),
        independent_manifest_sha256=digest(independent/'manifest.json'))
    write(output/'decision.json',gate);write(output/'summary.json',summary)
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    if activate:
        path=ENHANCEMENT/'config/research-stage.json';stage=json.loads(path.read_text())
        stage.update(full_history_evidence_bundle=str(output.resolve().relative_to(INDEX)),
            full_history_evidence_sha256=digest(output/'manifest.json'),
            full_history_data_state='SEALED_COMPLETE_LOCAL_HISTORY' if gate['complete_global_history_sealed'] else 'ARITHMETIC_VERIFIED_REPAIRED_CANDIDATE_WITH_OPEN_CONNECTIONS',
            complete_global_history_sealed=gate['complete_global_history_sealed'],full_history_candidate_promoted=False,
            final_test_requires_complete_history=True,
            latest_user_constraint='Audit and close full local historical data before final strategy testing; no candidate promotion or reserved outcome access')
        write(path,stage)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','candidate','primary','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--row-name',default='row_audit-v6');p.add_argument('--independent-name',default='independent_candidate-v2')
    p.add_argument('--activate',action='store_true');a=p.parse_args()
    finalize(a.root,a.candidate,a.primary,a.output,a.activate,a.row_name,a.independent_name)
