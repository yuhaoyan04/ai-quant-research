"""Reconcile group attribution and stress frozen targets without selecting new parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.execution_costs import CostModel
from index_build.retrospective import paired_metrics
from index_build.sources import digest
from study_index_execution import replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--risk-audit',type=Path)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new diagnostic directory')
    args.output.mkdir(parents=True)
    manifest=json.loads((args.study/'summary.json').read_text())
    for n in ['daily.csv','attribution.parquet','targets.parquet','target_audit.csv']:
        if digest(args.study/n)!=manifest['files'][n]:raise ValueError(f'Changed study artifact {n}')
    cache=json.loads((args.inputs/'manifest.json').read_text())
    for n in ['market.parquet','official.csv','delistings.csv']:
        if digest(args.inputs/n)!=cache['files'][n]:raise ValueError(f'Changed research input {n}')
    daily=pd.read_csv(args.study/'daily.csv')
    groups=pd.read_parquet(args.study/'attribution.parquet')
    for kind,part in groups.groupby('group_type'):
        totals=part.groupby(['trade_date','strategy']).gross_return.sum()
        check=daily.set_index(['trade_date','strategy'])
        difference=totals-check.net_return-check.cost_fraction
        if difference.abs().max()>1e-12:raise ValueError('Stock-group contributions do not reconcile')
    paired=groups.pivot(index=['trade_date','group_type','group'],columns='strategy',values='gross_return')
    paired=paired.drop(columns='passive_weekly').sub(paired.passive_weekly,axis=0).stack().rename('gross_active').reset_index()
    paired['month']=paired.trade_date.str[:7]
    monthly=paired.groupby(['month','strategy','group_type','group'],as_index=False).gross_active.sum()
    monthly.to_csv(args.output/'monthly_attribution.csv',index=False)
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    net=(wide.drop(columns='passive_weekly').sub(wide.passive_weekly,axis=0))
    net.index.name='trade_date'
    monthly_return=net.groupby(net.index.str[:7]).sum().stack().rename('arithmetic_net_active').reset_index()
    monthly_return.columns=['month','strategy','arithmetic_net_active']
    monthly_return.to_csv(args.output/'monthly_net_active.csv',index=False)
    incremental=pd.concat([paired_metrics(daily,'cost_reference',start=a,end=z,label=k)
        for k,a,z in [('development_2020_2021','2020-01-01','2021-12-31'),
                       ('diagnostic_2022_2024','2022-01-01','2024-12-31'),
                       ('year_2024','2024-01-01','2024-12-31')]])
    incremental.to_csv(args.output/'paired_improvement.csv',index=False)
    raw=pd.read_parquet(args.inputs/'market.parquet')
    market=dict(iter(raw.groupby('trade_date',sort=True)))
    official=pd.read_csv(args.inputs/'official.csv').set_index('trade_date').total_return_daily_return
    zero=pd.read_csv(args.inputs/'delistings.csv')
    zero_marks=dict(zip(zero.security_id,zero.delisting_date,strict=True))
    targets=pd.read_parquet(args.study/'targets.parquet')
    stock_rows=[]

    def stock_observer(day,strategy,instruments,prior,pnl,cost):
        if strategy in {'passive_weekly','cost_reference','smooth_cost','smooth_calibrated_cost'} and day.startswith('2024-10'):
            active=(prior>0)|(pnl!=0)
            stock_rows.append(pd.DataFrame(dict(trade_date=day,strategy=strategy,security_id=instruments[active],
                                               prior_weight=prior[active],gross_contribution=pnl[active])))

    # Repeat the main cost model to obtain stock attribution; enforce equality to the dynamic run.
    repeated=replay(targets,market,official,'open',0,cost_model=CostModel(add_exchange_fees=True),
        prior_close_sizing=True,capital_cny=1e9,delisting_zero_marks=zero_marks,account_observer=stock_observer)
    if not np.allclose(repeated.net_return,daily.net_return,rtol=0,atol=2e-12):
        raise ValueError('Frozen targets failed to reproduce the dynamic account')
    stock=pd.concat(stock_rows,ignore_index=True).groupby(['security_id','strategy']).agg(
        gross_contribution=('gross_contribution','sum'),mean_prior_weight=('prior_weight','mean'))
    stocks=stock.gross_contribution.unstack().fillna(0)
    for name in ['cost_reference','smooth_cost','smooth_calibrated_cost']:stocks[name]-=stocks.passive_weekly
    stocks[['cost_reference','smooth_cost','smooth_calibrated_cost']].to_csv(args.output/'october_stock_contributions.csv')
    stressed=replay(targets,market,official,'open',0,
        cost_model=CostModel(add_exchange_fees=True,half_spread_bp=6.,impact_coefficient=1.),
        prior_close_sizing=True,capital_cny=1e9,delisting_zero_marks=zero_marks)
    stressed.to_csv(args.output/'cost_stress_daily.csv',index=False)
    metrics=pd.concat([paired_metrics(stressed,'passive_weekly',start=a,end=z,label=k)
        for k,a,z in [('development_2020_2021','2020-01-01','2021-12-31'),
                       ('diagnostic_2022_2024','2022-01-01','2024-12-31'),
                       ('year_2024','2024-01-01','2024-12-31')]])
    metrics.to_csv(args.output/'cost_stress_metrics.csv',index=False)
    if args.risk_audit is not None:
        forecasts=pd.read_csv(args.risk_audit/'paired_forecasts.csv')
        cal=pd.read_csv(args.study/'risk_calibration.csv')
        matured=cal.loc[cal.matured_windows.gt(0)]
        if not matured.latest_label_end.lt(matured.risk_date).all():
            raise ValueError('Risk calibration uses an unmatured label')
        corrected=forecasts.loc[forecasts.model.eq('slow')].merge(
            cal[['trade_date','variance_multiplier']],on='trade_date',validate='one_to_one')
        corrected['model']='calibrated_expanding'
        corrected['forecast_variance']*=corrected.variance_multiplier
        ratio=corrected.realized_variance/corrected.forecast_variance
        corrected['qlike']=ratio-np.log(ratio)-1
        risk=pd.concat([forecasts,corrected],ignore_index=True)
        risk['year']=risk.trade_date.str[:4]
        scored=risk.groupby(['year','model']).agg(windows=('trade_date','size'),mean_qlike=('qlike','mean'),
            forecast_sum=('forecast_variance','sum'),realized_sum=('realized_variance','sum')).reset_index()
        scored['forecast_to_realized']=scored.forecast_sum/scored.realized_sum
        scored.to_csv(args.output/'risk_calibration_compare.csv',index=False)
    summary=dict(scope='post_replay_diagnostics_previously_viewed_data',formal_trading_admission=False,
        holdout_accessed=False,stock_group_reconciliation_passed=True,frozen_targets_reproduced=True,
        input_sha256={str(p):digest(p) for p in [args.study/'summary.json',args.inputs/'manifest.json',Path(__file__)]},
        stress_targets_refitted=False,files={p.name:digest(p) for p in args.output.glob('*') if p.is_file()})
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(metrics[metrics.window.eq('diagnostic_2022_2024')][
        ['strategy','geometric_net_excess','active_sharpe']].to_string(index=False),flush=True)


if __name__=='__main__':main()
