"""Audit cumulative development experiments without accessing test outcomes."""

import argparse
import json

import numpy as np
import pandas as pd
from pathlib import Path

from index_build.sources import digest
from index_build.development_gate import access_decision
from index_paths import ENHANCEMENT
from check_targeted_results import check_metrics
from study_frozen_scores import FIELDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=ENHANCEMENT/'analysis/csi1000-development-evidence-v3')
    p.add_argument('--require-pass',action='store_true',help='Exit 2 unless the complete development gate passes')
    a=p.parse_args();root=a.bundle
    for name,expected in json.loads((root/'manifest.json').read_text())['files'].items():
        assert digest(root/name)==expected,name
    summary=json.loads((root/'summary.json').read_text())
    assert summary['test_data_remain_sealed'] and not summary['holdout_accessed']
    assert not summary['independent_evaluation_passed'] and not summary['formal_trading_admission']
    daily=pd.read_csv(root/'all_daily.csv')
    assert daily.trade_date.max()=='2024-12-31' and daily.groupby('strategy').size().eq(1212).all()
    assert daily.missing_weight.max()==0 and daily.cash_cny.min()>=0
    previous=daily.groupby('strategy').nav.shift().fillna(1e9)
    fees=daily[['commission_cny','stamp_cny','transfer_cny','half_spread_cny','impact_cny']].sum(axis=1)
    assert (daily.nav-previous-daily.overnight_pnl_cny-daily.intraday_pnl_cny+fees).abs().max()<1e-5
    for filename,control in [('metrics.csv','passive_weekly'),('incremental_old.csv','cost_reference'),
                             ('incremental_previous.csv','smooth_calibrated_cost')]:
        table=pd.read_csv(root/filename);check_metrics(daily,table,control)
        for _,window in table.groupby('window'):
            ordered=window.loc[~window.strategy.eq(control)].sort_values('p_two_sided')
            expected=np.minimum(1,np.maximum.accumulate(ordered.p_two_sided.to_numpy()*(len(ordered)-np.arange(len(ordered)))))
            np.testing.assert_allclose(ordered.holm_p_within_this_experiment,expected,atol=1e-14)
    check_metrics(daily,pd.read_csv(root/'study/official_metrics.csv'),'official')
    check_metrics(pd.read_csv(root/'diagnostics/cost_stress_daily.csv'),
                  pd.read_csv(root/'diagnostics/cost_stress_metrics.csv'),'passive_weekly')
    if (root/'all_stress_daily.csv').is_file():
        stress=pd.read_csv(root/'all_stress_daily.csv')
        assert set(stress.strategy)==set(daily.strategy) and stress.trade_date.max()<='2024-12-31'
        check_metrics(stress,pd.read_csv(root/'all_stress_metrics.csv'),'passive_weekly')
        check_metrics(daily,pd.read_csv(root/'all_official_metrics.csv'),'official')
    audit=pd.read_csv(root/'study/target_audit.csv')
    assert audit.groupby('strategy').size().eq(257).all()
    assert audit.predicted_te.max()<=.008+1e-7 and audit.active_share.max()<=.05+1e-7
    observed=json.loads((root/'online/industry_blend_observations.json').read_text())
    for o in observed:assert o['trade_date']<o['label_end']<o['available_date']<='2024-12-31'
    weights=pd.read_csv(root/'online/industry_blend_weights.csv')
    for row in weights.itertuples(index=False):
        past=[o for o in observed if o['available_date']<row.label_cutoff]
        assert row.label_cutoff<row.trade_date and len(past)==row.matured_cross_sections
        w=np.array([getattr(row,k) for k in FIELDS])
        assert w.min()>=0 and np.isclose(w.sum(),1)
        if not past:np.testing.assert_allclose(w,np.ones(4)/4);continue
        assert max(o['available_date'] for o in past)==row.last_label_available<row.label_cutoff
        gram=np.mean([o['gram'] for o in past],axis=0);cross=np.mean([o['cross'] for o in past],axis=0)
        scale=max(0.,(w@cross)/(w@gram@w));gradient=gram@(scale*w)-cross
        assert gradient.min()>-1e-8 and np.abs(scale*w*gradient).max()<1e-8
    coverage=pd.read_csv(root/'online/price_signal_coverage.csv')
    assert coverage.last_observation.le(coverage.signal_date).all()
    assert coverage.signal_date.lt(coverage.trade_date).all()
    assert coverage.groupby('signal').observations.first().to_dict()=={'momentum20':20,'reversal5':5}
    if (root/'training').is_dir():
        fits=pd.read_csv(root/'training/annual_fit_audit.csv')
        assert len(fits)==10 and fits.rows.gt(0).all()
        assert fits.last_label_known.lt(fits.fit_date).all()
        assert fits.last_feature_available.lt(fits.fit_date).all()
        assert fits.first_feature.str[:4].astype(int).eq(fits.fit_date.str[:4].astype(int)-3).all()
        predictions=pd.read_csv(root/'training/prediction_audit.csv')
        assert len(predictions)==257 and predictions.trade_date.max()<='2024-12-31'
        for name in ['max_feature_available','static_prediction_available_date','rolling_prediction_available_date']:
            assert predictions[name].lt(predictions.trade_date).all(),name
        assert predictions.prediction_coverage.ge(.8).all()
        labels=pd.read_csv(root/'training/open_label_audit.csv')
        assert labels.features_normalized_before_new_label_filter.all()
        assert labels.training_universe.eq('historical_all_market_not_future_index_members').all()
        assert labels.source_feature_rows.eq(labels.feature_rows+labels.excluded_uncertain_history).all()
        assert labels.year.max()==2023
        events=pd.read_csv(root/'training/price_link_events.csv')
        assert events.trade_date.max()<='2024-12-31'
    accepted=pd.read_csv(root/'acceptance.csv')
    checks=['pooled_ir','positive_years','positive_pooled_ci','cost_stress','latest_top5',
            'incremental_old','incremental_previous']
    assert (accepted[checks].all(axis=1)==accepted.historical_checks_passed).all()
    assert not accepted.research_sealed.any()
    assert summary['development_gate_passed']==bool(accepted.historical_checks_passed.any())
    if summary.get('acceptance_covers_entire_retained_family'):
        decision=access_decision(summary,accepted.to_dict('records'))
        if (root/'access_decision.json').is_file():assert decision==json.loads((root/'access_decision.json').read_text())
        stage_path=ENHANCEMENT/'config/research-stage.json'
        if stage_path.is_file() and root.resolve()==(ENHANCEMENT/'analysis/csi1000-development-evidence-v3').resolve():
            stage=json.loads(stage_path.read_text())
            if stage.get('old_strategy_evidence_is_legacy'):
                assert stage['legacy_strategy_evidence_manifest_sha256']==digest(root/'manifest.json')
                assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
            else:
                assert stage['evidence_manifest_sha256']==digest(root/'manifest.json')
                assert all(stage[key]==value for key,value in decision.items())
        assert set(accepted.strategy)==set(daily.strategy)-{'passive_weekly'}
        pooled=pd.read_csv(root/'metrics.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
        stress=pd.read_csv(root/'all_stress_metrics.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
        old=pd.read_csv(root/'incremental_old.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
        previous=pd.read_csv(root/'incremental_previous.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
        years=pd.read_csv(root/'metrics.csv').query("window in ['year_2022','year_2023','year_2024']")
        latest=years.loc[years.window.eq('year_2024')].set_index('strategy')
        for row in accepted.itertuples(index=False):
            name=row.strategy
            expected=[pooled.at[name,'active_sharpe']>=2,
                      years.loc[years.strategy.eq(name),'geometric_net_excess'].gt(0).all(),
                      pooled.at[name,'net_excess_ci_low']>0,
                      stress.at[name,'active_sharpe']>=1.5 and stress.at[name,'geometric_net_excess']>0,
                      latest.at[name,'top_five_zeroed_excess']>0,
                      old.at[name,'geometric_net_excess']>0 and old.at[name,'holm_p_within_this_experiment']<=.05,
                      previous.at[name,'geometric_net_excess']>0 and previous.at[name,'holm_p_within_this_experiment']<=.05]
            assert [getattr(row,k) for k in checks]==expected,name
        print(json.dumps(decision,ensure_ascii=False))
        if a.require_pass and not decision['development_gate_passed']:raise SystemExit(2)
    elif a.require_pass:raise SystemExit('Complete-family acceptance is required')
    print('Cumulative returns, fees, causal fits, weighted NNLS and sealed-test state verified')


if __name__=='__main__':main()
