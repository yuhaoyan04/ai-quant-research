"""Publish compact phase lineage and a sealed-test decision without reading test data."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import pandas as pd

from index_build.development_gate import access_decision
from index_build.sources import digest
from index_paths import ENHANCEMENT, INDEX


PHASES=[
    ('signal_alignment','signal-alignment-20261207','7d484b9','csi1000-signal-alignment-study-v1'),
    ('price_and_impact','price-impact-20261207','3dea7e8','csi1000-price-impact-study-v4'),
    ('verified_open_models','open-aligned-verified-20261207','6a6dde0','csi1000-open-aligned-study-v2'),
    ('joint_projection','joint-projection-20261207','1dc0278','csi1000-joint-projection-study-v1'),
    ('risk_allocation','risk-allocation-20261207','e0fa6e1','csi1000-risk-allocation-study-v2'),
]


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--stage-output',type=Path,required=True);a=p.parse_args();a.bundle=a.bundle.resolve()
    phases=[]
    for label,spec,commit,study in PHASES:
        source=ENHANCEMENT/'data'/study;protocol=json.loads((source/'protocol.json').read_text())
        config=ENHANCEMENT/'config'/f'{spec}.json'
        if digest(config)!=protocol['spec_sha256']:raise ValueError(f'Changed phase specification {spec}')
        target=a.bundle/'phases'/label;target.mkdir(parents=True,exist_ok=True)
        for name in ['protocol.json','summary.json','metrics.csv','official_metrics.csv','target_audit.csv']:
            copy2(source/name,target/name)
        phases.append(dict(label=label,spec_file=str(config.relative_to(INDEX)),
            spec_sha256=digest(config),spec_commit_before_outcome_evaluation=commit,
            source_study=str(source.relative_to(INDEX)),summary_sha256=digest(source/'summary.json'),
            candidates=protocol['candidates'],holdout_accessed=False))
    write(a.bundle/'phase_history.json',dict(phases=phases,additional_completed_candidates=23,
        total_retained_candidates=36,old_failed_candidates_retained=True,thresholds_changed=False,
        numerical_failures_not_financial_hypotheses=True,new_independent_out_of_sample_claim=False))
    write(a.bundle/'input_revision.json',dict(
        prototype_spec_commit='c58ffa3',verified_spec_commit='6a6dde0',
        prototype_outcomes_inspected_before_revision=False,
        prototype_study_not_used_for_strategy_selection=True,
        reason='Unconfirmed historical price links in old prepared feature windows; verification is incomplete, not proof of incorrect prices',
        uncertain_same_day_feature_rows_2019=6,excluded_past252_feature_rows_2019=29477,
        preliminary_incomplete_calendar_count_2019=29420,
        corrected_calendar_first='2015-01-05',
        maximum_feature_lookback_sessions=252,
        only_events_on_or_before_feature_day_used=True,reranked_before_forward_label_filter=True,
        source_dataset_manifest_sha256=digest(ENHANCEMENT/'data/csi1000-open-aligned-labels-v2/manifest.json'),
        archived_score_training_refitted=False,archived_score_training_fully_reverified=False,
        archived_score_filter_does_not_repair_original_training=True))
    prepared=INDEX.parent/'A-Share/data/processed/a_share_seasoned_inputs_repaired_v24'
    source=json.loads((prepared/'manifest.json').read_text())
    features=pd.read_parquet(prepared/source['partitions']['2019']['files']['rankx']['path'],
                             columns=['security_id','trade_date'])
    features['trade_date']=features.trade_date.astype(str)
    events=pd.read_csv(a.bundle/'training/price_link_events.csv')
    examples=features.merge(events,on=['security_id','trade_date'],validate='one_to_one')
    assert len(examples)==6
    examples.to_csv(a.bundle/'training/uncertain_feature_examples_2019.csv',index=False)
    # Presence in a historical cohort is checked without filtering by subsequent survival.
    train=pd.read_parquet(ENHANCEMENT/'data/csi1000-open-aligned-labels-v2/2017.parquet',
                          columns=['security_id','label'])
    ids=['sh.600069','sh.600090','sh.600093','sh.600175','sh.600277','sh.600290']
    counts=train.loc[train.label.notna()&train.security_id.isin(ids)].groupby('security_id').size()
    counts.rename('finite_open_labels_2017').to_csv(a.bundle/'training/subsequently_delisted_presence.csv')
    numerical=[]
    for run in ['csi1000-price-impact-study-v2','csi1000-price-impact-study-v3']:
        path=ENHANCEMENT/'data'/run/'failure.json'
        numerical.append(dict(run=run,**json.loads(path.read_text()),failure_sha256=digest(path)))
    statuses=pd.read_csv(ENHANCEMENT/'data/csi1000-price-impact-study-v4/target_audit.csv')
    statuses=statuses.loc[statuses.strategy.eq('equal_four_exact_impact')].status.value_counts().to_dict()
    write(a.bundle/'numerical_recovery.json',dict(failed_runs=numerical,
        final_exact_impact_status_counts={k:int(v) for k,v in statuses.items()},
        recovery='scale the power epigraph by benchmark weights; fixed retries on identical matrices',
        residual_max=1e-7,duality_gap_relative_max=1e-6,skipped_target_dates=0,
        risk_constraints_relaxed=False,
        allocation_preflight_failure='v1 omitted long-only/name clipping before risk_bound; fixed in immutable v2 cache before any return table was generated',
        cumulative_export_failure='v2 lacked a synthetic official control arm; preserved locally, fixed in v3 without changing any portfolio returns'))
    summary=json.loads((a.bundle/'summary.json').read_text())
    decision=access_decision(summary,pd.read_csv(a.bundle/'acceptance.csv').to_dict('records'))
    write(a.bundle/'access_decision.json',decision)
    write(a.bundle/'manifest.json',dict(scope='public_derived_cumulative_development_evidence',
        holdout_accessed=False,files={str(f.relative_to(a.bundle)):digest(f)
            for f in sorted(a.bundle.rglob('*')) if f.is_file() and f!=a.bundle/'manifest.json'}))
    write(a.stage_output,dict(**decision,evidence_bundle=str(a.bundle.relative_to(INDEX)),
        evidence_manifest_sha256=digest(a.bundle/'manifest.json'),
        active_development_years=[2020,2021,2022,2023,2024],reserved_years=[2025,2026],
        latest_user_constraint='Keep iterating in development; do not open reserved outcomes until development acceptance passes',
        supersedes_active_status_of='frozen-stability-challenger-20261207.json',
        old_candidate_protocol_retained_as_history=True,formal_trading_admission=False))
    print(json.dumps(decision))


if __name__=='__main__':main()
