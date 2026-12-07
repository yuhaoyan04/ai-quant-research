"""Attach verified score semantics and a proposed, still-locked evaluation protocol."""

import argparse
import json
from pathlib import Path

from index_build.sources import digest
from index_paths import ENHANCEMENT, INDEX


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--phase1-study',type=Path,required=True)
    p.add_argument('--protocol-output',type=Path,required=True)
    a=p.parse_args()
    source=INDEX.parent/'A-Share/data/processed/a_share_framework_transfer_scores_repaired_v24/manifest.json'
    m=json.loads(source.read_text());runner=INDEX.parent/'A-Share/scripts/fit_framework_transfer.py'
    if digest(runner)!=m['runner_sha256']:
        raise ValueError('Score semantics require the actual, unchanged fitted runner')
    proof=dict(source_manifest_sha256=digest(source),runner_sha256=digest(runner),
        source_runner_matches_fitted_manifest=True,underlying_models=['XGBoost','RandomForest','Ridge'],
        score_heads=['xgboost_plain_score','xgboost_defensive_score','rf_plain_score','ridge_plain_score'],
        defensive_formula='rank(XGBoost prediction) - 0.65 * mean(rankx(volatility_60d), rankx(downside_volatility_60d), rankx(market_residual_vol_60d))',
        defensive_is_independent_model=False,coefficient_0_65_retuned_in_this_study=False,
        original_supervision='vwap5d, 14:50 to 14:55 window',
        online_stacking_supervision='five-session open-to-open ranks',
        source_reference='A-Share/scripts/fit_framework_transfer.py:191-206')
    write(a.bundle/'score_semantics.json',proof)
    write(a.bundle/'phase_history.json',dict(
        first_spec='enhancement/config/stability-20261207.json',first_spec_committed_before_evaluation='68e9f3e',
        ablation_spec='enhancement/config/stability-ablation-20261207.json',ablation_spec_commit='bfde707',
        ablation_after_first_results_viewed=True,first_stage_summary_sha256=digest(a.phase1_study/'summary.json'),
        no_independent_out_of_sample_claim=True,previous_period_metadata_is_not_new_holdout_materialization=True))
    files={str(f.relative_to(a.bundle)):digest(f) for f in sorted(a.bundle.rglob('*'))
           if f.is_file() and f!=a.bundle/'manifest.json'}
    write(a.bundle/'manifest.json',dict(scope='public_derived_stability_evidence',files=files))
    spec=ENHANCEMENT/'config/stability-ablation-20261207.json'
    contract=dict(state='AWAITING_EXPLICIT_RESERVED_PERIOD_AUTHORIZATION',candidate='equal_four_cost',
        research_status='exploratory_challenger_not_sealed',source_spec_sha256=digest(spec),
        research_evidence_sha256=digest(a.bundle/'manifest.json'),rules=json.loads(spec.read_text())['rules']['equal_four_cost'],
        score_heads=proof['score_heads'],rank_smoothing='current and previous trading-week ranks equally weighted',
        parameters=dict(tail_threshold=.6,retention_bp=3.,capital_cny=1000000000,score_lag_sessions=2,
                        risk_lag_sessions=1,risk_cap_annual=.008),
        proposed_reserved_period=['2025-01-01','2026-11-25'],reserved_period_outcome_access_authorized=False,
        pristine_independent_holdout_claim=False,formal_trading_admission=False,
        no_refitting_or_selection_after_reserved_outcomes=True,
        fixed_controls=['passive_weekly','cost_reference','smooth_calibrated_cost'],
        policy_source='../A-Share/config/research_access_policy.yaml',
        policy_rule='Only after final protocol confirmation and explicit user instruction; elapsed time is not approval.',
        acceptance=json.loads((ENHANCEMENT/'config/stability-20261207.json').read_text())['research_seal_requirements'])
    write(a.protocol_output,contract)
    print('Score runner verified; challenger protocol prepared; reserved outcomes remain locked')


if __name__=='__main__':main()
