"""Publish aggregate evidence for the targeted iteration, retaining private stock-level inputs."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT,REPLICATION


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,required=True)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--diagnostics',type=Path,required=True)
    parser.add_argument('--risk-audit',type=Path,required=True)
    parser.add_argument('--provider',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new public snapshot directory')
    args.output.mkdir(parents=True)
    sections={
        'index':(args.index,['summary.json','protocol.json','daily.csv','metrics.csv','rolling_te.csv',
                             'early_membership_checks.csv','official_event_checks.csv']),
        'strategy':(args.study,['summary.json','protocol.json','daily.csv','metrics.csv','official_metrics.csv',
                                'target_audit.csv','risk_calibration.csv']),
        'diagnostics':(args.diagnostics,['summary.json','monthly_attribution.csv','monthly_net_active.csv',
            'paired_improvement.csv','cost_stress_daily.csv','cost_stress_metrics.csv',
            'october_stock_contributions.csv','risk_calibration_compare.csv']),
        'risk':(args.risk_audit,['manifest.json','paired_forecasts.csv','yearly_risk_calibration.csv','excluded_windows.csv']),
        'sources':(args.provider,['summary.json','membership_checks.csv','provider_records.json']),
    }
    for name,(source,files) in sections.items():
        dest=args.output/name;dest.mkdir()
        for filename in files:copy2(source/filename,dest/filename)
    cache=json.loads((args.inputs/'manifest.json').read_text())
    for filename in ['coverage.csv','delistings.csv']:
        if digest(args.inputs/filename)!=cache['files'][filename]:
            raise ValueError(f'Changed input cache: {filename}')
        copy2(args.inputs/filename,args.output/'strategy'/filename)
    copy2(args.inputs/'manifest.json',args.output/'sources/input_manifest.json')
    daily=pd.read_csv(args.index/'daily.csv')
    records=[]
    for variant,frame in daily.groupby('variant',sort=False):
        returns=frame.total_active.dropna()
        for n in [63,126]:
            rolling=returns.rolling(n,min_periods=n).std()*np.sqrt(252)
            records.append(dict(variant=variant,first_close=frame.trade_date.iloc[0],last_close=frame.trade_date.iloc[-1],
                returns=len(returns),annual_tracking_error=returns.std()*np.sqrt(252),rolling_sessions=n,
                rolling_windows=int(rolling.notna().sum()),maximum_rolling_te=rolling.max(),
                windows_above_0_5pct=int(rolling.gt(.005).sum()),
                annual_mean_bias=returns.mean()*252,
                ending_relative_gap=frame.total_nav.iloc[-1]/frame.official_total_nav.iloc[-1]-1,
                rule_inferred_security_dates=2 if variant=='rule_inferred_early' else 0))
    pd.DataFrame(records).to_csv(args.output/'index/acceptance.csv',index=False)
    old=ENHANCEMENT/'data/csi1000-retrospective-v1/weekly_benchmark.parquet'
    new=args.index/'weekly_benchmark.parquet'
    pd.testing.assert_frame_equal(pd.read_parquet(old),pd.read_parquet(new))
    evidence=dict(scope='historical_membership_and_rule_inference_not_original_official_annex',
        announcement_urls={
            'original_methodology':'https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=2998',
            '2014_review':'https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=3596',
            '2015_review':'https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=4084'},
        original_2014_methodology_excludes_csi800=True,
        conflicting_securities=['sh.601872','sz.002505'],provider_csi1000_exit_date='2014-12-16',
        provider_csi500_entry_date='2014-12-15',inferred_exit_date='2014-12-15',
        source_bytes_modified=False,original_official_early_annex_recovered=False,
        enhancement_2020_2024_baskets_unchanged=True,
        old_weekly_basket_sha256=digest(old),new_weekly_basket_sha256=digest(new),
        formal_trading_admission=False)
    (args.output/'sources/interpretation.json').write_text(json.dumps(evidence,indent=2)+'\n')
    phases=[]
    for name in ['targeted-20261207.json','targeted-risk-calibration-20261207.json','targeted-factorial-20261207.json']:
        path=ENHANCEMENT/'config'/name;spec=json.loads(path.read_text())
        phases.append(dict(spec_file=name,spec_sha256=digest(path),candidates=spec['candidates']))
    (args.output/'phase_history.json').write_text(json.dumps(dict(phases=phases,
        later_samples_already_viewed=True,new_independent_out_of_sample_claim=False,
        tail_threshold_changed=False,retention_parameter_changed=False,
        development_selection='style_neutral_cost',exploratory_later_leader='smooth_calibrated_cost',
        frozen_trading_policy_automatically_promoted=False),indent=2)+'\n')
    manifest=dict(scope='public_aggregate_targeted_iteration',formal_trading_admission=False,
        holdout_accessed=False,files={str(p.relative_to(args.output)):digest(p)
            for p in sorted(args.output.rglob('*')) if p.is_file()})
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Exported {len(manifest["files"])} aggregate evidence files',flush=True)


if __name__=='__main__':main()
