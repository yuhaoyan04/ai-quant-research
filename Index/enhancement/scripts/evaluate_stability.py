"""Publish paired mechanism tests and a fail-closed research acceptance decision."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.retrospective import paired_metrics
from index_build.online_blend import matured_stack_weights
from index_build.sources import digest
from index_paths import ENHANCEMENT
from study_frozen_scores import FIELDS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--diagnostics',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prior-bundle',type=Path,
                        help='Cumulative earlier public development results; all returns must end by 2024')
    parser.add_argument('--training-dataset',type=Path,
                        help='Optional verified pre-2024 model-training cache for public lineage audits')
    parser.add_argument('--history-bundle',type=Path,nargs='*',default=[],
                        help='Earlier aggregate bundles supplying stress returns for the entire retained family')
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new evidence directory')
    args.output.mkdir(parents=True)
    for folder in [args.study,args.diagnostics]:
        summary=json.loads((folder/'summary.json').read_text())
        assert not summary['formal_trading_admission'] and not summary['holdout_accessed']
        for name,expected in summary['files'].items():
            if (folder/name).is_file():assert digest(folder/name)==expected,name
    previous=ENHANCEMENT/'analysis/csi1000-targeted-iteration-v2/strategy'
    prior_daily=args.prior_bundle/'all_daily.csv' if args.prior_bundle else previous/'daily.csv'
    old=pd.read_csv(prior_daily);new=pd.read_csv(args.study/'daily.csv')
    if old.trade_date.max()>'2024-12-31' or new.trade_date.max()>'2024-12-31':
        raise ValueError('Development evaluation cannot access test returns')
    shared=set(old.strategy)&set(new.strategy)
    for name in shared:
        a=old.loc[old.strategy.eq(name)].set_index('trade_date').net_return
        b=new.loc[new.strategy.eq(name)].set_index('trade_date').net_return
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)
    union=pd.concat([old.loc[~old.strategy.isin(shared)],new],ignore_index=True)
    union=union.sort_values(['trade_date','strategy'])
    union.to_csv(args.output/'all_daily.csv',index=False)
    wide=union.pivot(index='trade_date',columns='strategy',values='net_return')
    active=wide.drop(columns='passive_weekly').sub(wide.passive_weekly,axis=0)
    rolling=[]
    for length in [126,252]:
        ratio=np.sqrt(252)*active.rolling(length).mean()/active.rolling(length).std()
        records=ratio.loc['2022-01-01':'2024-12-31'].stack().rename('active_sharpe').reset_index()
        records['rolling_sessions']=length;rolling.append(records)
    pd.concat(rolling,ignore_index=True).to_csv(args.output/'rolling_active_ir.csv',index=False)
    windows={'development_2020_2021':('2020-01-01','2021-12-31'),
             'diagnostic_2022_2024':('2022-01-01','2024-12-31'),
             'all_viewed_2020_2024':('2020-01-01','2024-12-31'),
             **{f'year_{y}':(f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)}}
    all_metrics=[]
    for control,name in [('passive_weekly','metrics.csv'),('cost_reference','incremental_old.csv'),
                         ('smooth_calibrated_cost','incremental_previous.csv')]:
        frame=pd.concat([paired_metrics(union,control,start=a,end=z,label=k) for k,(a,z) in windows.items()])
        frame.to_csv(args.output/name,index=False);all_metrics.append(frame)
    metrics,old_increment,new_increment=all_metrics
    spec=json.loads((args.study/'protocol.json').read_text())
    stress=pd.read_csv(args.diagnostics/'cost_stress_metrics.csv')
    acceptance_names=spec['candidates']
    if args.history_bundle:
        frames=[]
        for bundle in args.history_bundle:
            manifest=json.loads((bundle/'manifest.json').read_text())
            relative='diagnostics/cost_stress_daily.csv';path=bundle/relative
            if digest(path)!=manifest['files'][relative]:raise ValueError(f'Changed stress evidence: {path}')
            frame=pd.read_csv(path)
            if frame.trade_date.max()>'2024-12-31':raise ValueError('Stress evidence crosses the test boundary')
            frames.append(frame)
        frames.append(pd.read_csv(args.diagnostics/'cost_stress_daily.csv'))
        accumulated=frames[0]
        for frame in frames[1:]:
            common=set(accumulated.strategy)&set(frame.strategy)
            for name in common:
                left=accumulated.loc[accumulated.strategy.eq(name)].set_index('trade_date').net_return
                right=frame.loc[frame.strategy.eq(name)].set_index('trade_date').net_return
                pd.testing.assert_index_equal(left.index,right.index)
                np.testing.assert_allclose(left,right,atol=2e-12,rtol=0)
            accumulated=pd.concat([accumulated.loc[~accumulated.strategy.isin(common)],frame],ignore_index=True)
        if set(accumulated.strategy)!=set(union.strategy):raise ValueError('Every retained candidate needs stress evidence')
        accumulated.sort_values(['trade_date','strategy']).to_csv(args.output/'all_stress_daily.csv',index=False)
        stress=pd.concat([paired_metrics(accumulated,'passive_weekly',start=a,end=z,label=k)
                          for k,(a,z) in windows.items()])
        stress.to_csv(args.output/'all_stress_metrics.csv',index=False)
        official_arm=union.groupby('trade_date',as_index=False).official_return.first().rename(columns={'official_return':'net_return'})
        official_arm=official_arm.assign(strategy='official',turnover_one_way=0.,cost_fraction=0.)
        with_official=pd.concat([union,official_arm],ignore_index=True)
        official=pd.concat([paired_metrics(with_official,'official',start=a,end=z,label=k) for k,(a,z) in windows.items()])
        official.to_csv(args.output/'all_official_metrics.csv',index=False)
        acceptance_names=sorted(set(union.strategy)-{'passive_weekly'})
    limits=spec['research_seal_requirements'];checks=[]
    for name in acceptance_names:
        pooled=metrics.loc[metrics.strategy.eq(name)&metrics.window.eq('diagnostic_2022_2024')].iloc[0]
        year=metrics.loc[metrics.strategy.eq(name)&metrics.window.isin(['year_2022','year_2023','year_2024'])]
        latest=year.loc[year.window.eq('year_2024')].iloc[0]
        s=stress.loc[stress.strategy.eq(name)&stress.window.eq('diagnostic_2022_2024')].iloc[0]
        p_old=old_increment.loc[old_increment.strategy.eq(name)&old_increment.window.eq('diagnostic_2022_2024')].iloc[0]
        p_new=new_increment.loc[new_increment.strategy.eq(name)&new_increment.window.eq('diagnostic_2022_2024')].iloc[0]
        flags=dict(pooled_ir=bool(pooled.active_sharpe>=limits['pooled_active_sharpe_min']),
            positive_years=bool(year.geometric_net_excess.gt(0).all()),
            positive_pooled_ci=bool(pooled.net_excess_ci_low>0),
            cost_stress=bool(s.active_sharpe>=limits['stress_active_sharpe_min'] and s.geometric_net_excess>0),
            latest_top5=bool(latest.top_five_zeroed_excess>0),
            incremental_old=bool(p_old.geometric_net_excess>0 and p_old.holm_p_within_this_experiment<=limits['incremental_holm_p_max']),
            incremental_previous=bool(p_new.geometric_net_excess>0 and p_new.holm_p_within_this_experiment<=limits['incremental_holm_p_max']))
        historical=all(flags.values())
        # This experiment only accesses previously viewed history. It cannot manufacture an independent evaluation.
        flags['independent_frozen_evaluation']=False
        checks.append(dict(strategy=name,**flags,historical_checks_passed=historical,
            research_sealed=all(flags.values()),formal_trading_admission=False,
            active_sharpe=pooled.active_sharpe,geometric_net_excess=pooled.geometric_net_excess,
            latest_ir=latest.active_sharpe,old_holm_p=p_old.holm_p_within_this_experiment,
            previous_holm_p=p_new.holm_p_within_this_experiment))
    pd.DataFrame(checks).to_csv(args.output/'acceptance.csv',index=False)
    for section,folder,files in [
        ('study',args.study,['protocol.json','summary.json','metrics.csv','official_metrics.csv','target_audit.csv','risk_calibration.csv']),
        ('diagnostics',args.diagnostics,['summary.json','cost_stress_metrics.csv','cost_stress_daily.csv','monthly_attribution.csv',
          'monthly_net_active.csv','paired_improvement.csv','risk_calibration_compare.csv']),
        ('online',args.inputs,['blend_weights.csv','blend_observations.json','blend_excluded.csv','coverage.csv','manifest.json']+
         [n for n in ['industry_blend_weights.csv','industry_blend_observations.json','signal_breadth.csv',
                       'price_signal_coverage.csv','risk_allocation_coverage.csv'] if (args.inputs/n).is_file()])]:
        target=args.output/section;target.mkdir()
        for name in files:copy2(folder/name,target/name)
    if args.training_dataset is not None:
        training=args.output/'training';training.mkdir()
        dataset_manifest=json.loads((args.training_dataset/'manifest.json').read_text())
        if dataset_manifest['holdout_accessed']:raise ValueError('Training cache crosses the test boundary')
        for name in ['annual_fit_audit.csv','prediction_audit.csv','open_label_audit.csv','fit_protocol.json']:
            copy2(args.inputs/name,training/name)
        for name in ['price_link_events.csv','price_calendar.csv','manifest.json']:
            copy2(args.training_dataset/name,training/name)
    observations=json.loads((args.inputs/'blend_observations.json').read_text())
    for row in observations:
        assert row['trade_date']<row['label_end']<row['available_date']<='2024-12-31'
        row['gram']=np.asarray(row['gram']);row['cross']=np.asarray(row['cross'])
    requests=pd.read_csv(args.inputs/'blend_weights.csv')
    repeated=matured_stack_weights(observations,requests[['trade_date','label_cutoff']],FIELDS)
    repeated['last_label_available']=repeated.last_label_available.fillna('')
    requests['last_label_available']=requests.last_label_available.fillna('')
    pd.testing.assert_frame_equal(repeated,requests,atol=1e-13,rtol=0)
    # Only reuse the earlier dates-only disclosure. Do not inspect test-period outcome tables.
    metadata=ENHANCEMENT/'analysis/csi1000-stability-evidence-v2/previously_seen_periods.csv'
    copy2(metadata,args.output/'previously_seen_periods.csv')
    seen=pd.read_csv(metadata)
    summary=dict(scope='exploratory_stability_mechanism_tests',formal_trading_admission=False,
        holdout_accessed=False,independent_evaluation_passed=False,
        selected_on_development=json.loads((args.study/'summary.json').read_text())['selected_on_development'],
        current_unique_candidates=int(union.strategy.nunique()-1),
        acceptance_covers_entire_retained_family=bool(args.history_bundle),
        holm_scope=f'{union.strategy.nunique()-1} distinct candidates from the targeted and stability rounds; not the complete historical search',
        requires_increment_over=['cost_reference','smooth_calibrated_cost'],
        research_sealed=any(c['research_sealed'] for c in checks),
        development_gate_passed=any(c['historical_checks_passed'] for c in checks),
        test_data_remain_sealed=True,
        historical_checks_passed=[c['strategy'] for c in checks if c['historical_checks_passed']],
        previous_period_metadata_records=len(seen),
        input_sha256={str(p):digest(p) for p in [args.study/'summary.json',args.diagnostics/'summary.json',
                                                args.inputs/'manifest.json',prior_daily,Path(__file__)]})
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    files={str(p.relative_to(args.output)):digest(p) for p in sorted(args.output.rglob('*')) if p.is_file()}
    (args.output/'manifest.json').write_text(json.dumps(dict(scope='public_derived_stability_evidence',files=files),indent=2)+'\n')
    print(pd.DataFrame(checks).to_string(index=False),flush=True)


if __name__=='__main__':main()
