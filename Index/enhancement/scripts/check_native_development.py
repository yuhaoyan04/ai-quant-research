"""Reconcile post-seal native performance, cumulative comparisons and test access state."""

import json

import numpy as np
import pandas as pd

from index_build.data_release import final_test_decision
from index_build.sources import digest
from index_paths import ENHANCEMENT
from check_targeted_results import check_metrics
from evaluate_clean_development import combine


ROOT=ENHANCEMENT/'analysis/csi1000-native-development-20261208-v2'
DATA=ENHANCEMENT/'analysis/csi1000-clean-data-seal-20261208-v2'


def main():
    for name,expected in json.loads((ROOT/'manifest.json').read_text())['files'].items():assert digest(ROOT/name)==expected,name
    summary=json.loads((ROOT/'summary.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    assert not summary['holdout_accessed'] and not summary['formal_trading_admission']
    assert summary['cumulative_candidate_count']==44 and summary['current_candidate_count']==8
    daily=pd.read_csv(ROOT/'current_daily.csv');union=combine(daily,'all_daily.csv')
    assert set(daily.strategy)=={'passive_weekly',*summary['current_candidates']}
    assert daily.groupby('strategy').size().eq(1212).all() and daily.missing_weight.eq(0).all()
    previous=daily.groupby('strategy').nav.shift().fillna(1e9)
    fees=daily[['commission_cny','stamp_cny','transfer_cny','half_spread_cny','impact_cny']].sum(axis=1)
    assert (daily.nav-previous-daily.overnight_pnl_cny-daily.intraday_pnl_cny+fees).abs().max()<1e-5
    for file,control in [('metrics','passive_weekly'),('incremental_old','cost_reference'),('incremental_previous','smooth_calibrated_cost')]:
        table=pd.read_csv(ROOT/f'{file}.csv');check_metrics(union,table,control)
        for _,part in table.groupby('window'):
            ordered=part.loc[~part.strategy.eq(control)].sort_values('p_two_sided')
            expected=np.minimum(1,np.maximum.accumulate(ordered.p_two_sided.to_numpy()*(len(ordered)-np.arange(len(ordered)))))
            np.testing.assert_allclose(ordered.holm_p_within_this_experiment,expected,atol=1e-14)
    check_metrics(union,pd.read_csv(ROOT/'official_metrics.csv'),'official')
    stress=combine(pd.read_csv(ROOT/'stress_current_daily.csv'),'all_stress_daily.csv')
    check_metrics(stress,pd.read_csv(ROOT/'stress_metrics.csv'),'passive_weekly')
    acceptance=pd.read_csv(ROOT/'acceptance.csv');checks=['pooled_ir','positive_years','positive_pooled_ci','cost_stress',
        'latest_top5','incremental_old','incremental_previous']
    assert len(acceptance)==44 and acceptance.current_data_eligible.sum()==8
    assert set(acceptance.loc[acceptance.current_data_eligible,'strategy'])==set(summary['current_candidates'])
    assert acceptance.development_passed.eq(acceptance[checks].all(axis=1)&acceptance.current_data_eligible).all()
    metrics=pd.read_csv(ROOT/'metrics.csv')
    main_rows=metrics.loc[metrics.window.eq('diagnostic_2022_2024')].set_index('strategy')
    stress_rows=pd.read_csv(ROOT/'stress_metrics.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
    old=pd.read_csv(ROOT/'incremental_old.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
    prior=pd.read_csv(ROOT/'incremental_previous.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
    years=metrics.loc[metrics.window.isin(['year_2022','year_2023','year_2024'])]
    latest=years.loc[years.window.eq('year_2024')].set_index('strategy')
    for row in acceptance.itertuples(index=False):
        n=row.strategy
        expected=[main_rows.at[n,'active_sharpe']>=2,years.loc[years.strategy.eq(n),'geometric_net_excess'].gt(0).all(),
            main_rows.at[n,'net_excess_ci_low']>0,stress_rows.at[n,'active_sharpe']>=1.5 and stress_rows.at[n,'geometric_net_excess']>0,
            latest.at[n,'top_five_zeroed_excess']>0,old.at[n,'geometric_net_excess']>0 and old.at[n,'holm_p_within_this_experiment']<=.05,
            prior.at[n,'geometric_net_excess']>0 and prior.at[n,'holm_p_within_this_experiment']<=.05]
        assert [getattr(row,c) for c in checks]==expected,n
    choice=metrics.loc[metrics.window.eq('development_2020_2021')&metrics.strategy.isin(summary['current_candidates'])]
    assert choice.sort_values(['active_sharpe','strategy'],ascending=[False,True]).strategy.iloc[0]==summary['selected_on_development']
    data=json.loads((DATA/'static/receipt.json').read_text());orders=json.loads((DATA/'execution/receipt.json').read_text())
    development=json.loads((ROOT/'decision.json').read_text())
    assert development['data_component_manifests']==data['component_manifests']==summary['data_component_manifests']
    decision=final_test_decision(data,development,orders)
    assert decision==json.loads((ROOT/'final_test_gate.json').read_text())
    stage=json.loads((ENHANCEMENT/'config/research-stage.json').read_text())
    assert stage['evidence_manifest_sha256']==digest(ROOT/'manifest.json')
    assert stage['final_test_gate']==decision and stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Eight native candidates, 44 retained comparisons, matched accounts and separate data/strategy gates verified')


if __name__=='__main__':main()
