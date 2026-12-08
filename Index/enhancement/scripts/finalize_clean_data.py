"""Publish static and frozen-order data evidence; keep strategy-test access separate."""

import argparse
import json
from pathlib import Path
from shutil import copy2

from index_build.data_release import final_test_decision
from index_build.sources import digest
from index_paths import INDEX,ENHANCEMENT
from bind_clean_inputs import checked_manifest
from build_clean_features import write


def finalize(root,static,output,activate=False):
    if output.exists():raise ValueError('Use a new immutable public evidence directory')
    data=json.loads((root/'release.json').read_text())
    if digest(static/'manifest.json')!=data['public_evidence_manifest_sha256']:raise ValueError('Static data audit changed')
    for name,sha in json.loads((static/'manifest.json').read_text())['files'].items():
        if digest(static/name)!=sha:raise ValueError('Changed static evidence')
    execution=root/'execution-audit';checked_manifest(execution)
    orders=json.loads((execution/'receipt.json').read_text())
    if (not orders['all_planned_variants_completed'] or orders['failed_variants_excluded']
            or orders['holdout_accessed'] or orders['strategy_performance_inspected']
            or not orders['carried_valuations_verified'] or orders['unverified_held_marks']!=0
            or orders['data_component_manifests']!=data['component_manifests']):
        raise ValueError('Frozen development data coverage is incomplete')
    output.mkdir(parents=True)
    for name in ['static','execution','models']:(output/name).mkdir()
    for p in static.iterdir():
        if p.is_file():copy2(p,output/'static'/p.name)
    for name in ['receipt.json','protocol.json','target_audit.csv','annual_fit_audit.csv','prediction_audit.csv','valuation_coverage.csv']:
        copy2(execution/name,output/'execution'/name)
    copy2(execution/'manifest.json',output/'execution/source_manifest.json')
    copy2(root/'execution_input_block_examples.csv',output/'execution/execution_input_block_examples.csv')
    for label in ['open','close']:
        copy2(root/f'{label}-models-v2/fit_protocol.json',output/'models'/f'{label}_fit_protocol.json')
    write(output/'revision_history.json',dict(data_contract_commit='397c838',financial_exclusion_commit='568c2c3',
        model_coverage_plan_commit='338c2ae',strategy_performance_inspected_before_revisions=False,
        native_source_restores_600387=True,old_download_truncated_at_rows=2000,
        previous_rank_values_not_reused=True,year_boundary_fixed_without_reading_2025_prices=True,
        rejected_model_attempts=['open-models','close-models'],
        rejected_model_reason='label name shadowed by model path; invalid manifests; rejected before coverage replay',
        accepted_models=['open-models-v2','close-models-v2'],
        rejected_reference_attempts=['benchmark: metadata hash key mismatch','benchmark-v2: missing temporary-event capture date'],
        accepted_reference='benchmark-v3',old_financial_risk_retained_as_unsealed_control='risk',
        accepted_price_risk='risk-v2',original_data_overwritten=False))
    old_development=ENHANCEMENT/'analysis/csi1000-development-evidence-v3/access_decision.json'
    development=json.loads(old_development.read_text())
    decision=final_test_decision(data,development,orders)
    write(output/'final_test_gate.json',decision)
    summary=dict(scope='conditional_development_data_seal',research_data_sealed=True,
        data_component_manifests=data['component_manifests'],source_release_sha256=data['source_release_sha256'],
        feature_rows=data['feature_rows'],paired_labels=data['paired_labels'],risk_stock_rows=data['risk_stock_rows'],
        factor_count=data['factor_count'],target_stock_rows=data['target_stock_rows'],
        minimum_feature_coverage=data['minimum_feature_coverage'],
        frozen_active_variants=len(orders['frozen_variants']),annual_fits=20,target_dates=257,sessions=1212,
        unverified_held_marks=0,all_planned_variants_completed=True,final_strategy_test_allowed=False,
        current_version_strategy_performance_evaluated=False,old_36_candidates_are_legacy=True,
        source_unconfirmed_connections_retained=data['source_unconfirmed_connections_retained'],
        scope_first='2020-01-02',scope_last='2024-12-31',formal_trading_admission=False,production_approved=False,
        holdout_accessed=False,test_data_remain_sealed=True,
        physical_entitlement_ledger=False,static_data_release_sha256=digest(root/'release.json'),
        execution_data_manifest_sha256=digest(execution/'manifest.json'),
        legacy_development_decision_sha256=digest(old_development))
    write(output/'summary.json',summary)
    write(output/'manifest.json',dict(scope='public_native_data_seal_evidence',holdout_accessed=False,
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    if activate:
        stage_path=ENHANCEMENT/'config/research-stage.json';stage=json.loads(stage_path.read_text())
        stage.update(data_state='SEALED_CONDITIONAL_DEVELOPMENT_INPUTS_2020_2024',
            data_evidence_bundle=str(output.resolve().relative_to(INDEX)),data_evidence_sha256=digest(output/'manifest.json'),
            current_data_component_manifests=data['component_manifests'],
            current_version_strategy_performance_evaluated=False,old_strategy_evidence_is_legacy=True,
            final_test_gate=decision,latest_user_constraint='Seal data and frozen order coverage first; final strategy testing remains gated')
        write(stage_path,stage)
    print(json.dumps(dict(research_data_sealed=True,final_test_gate=decision)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--static-evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--activate',action='store_true');a=p.parse_args();finalize(a.root,a.static_evidence,a.output,a.activate)
