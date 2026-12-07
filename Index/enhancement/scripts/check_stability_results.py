"""Verify public stability results, NNLS optimality, timing and the non-seal decision."""

import json

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from check_targeted_results import check_metrics
from study_frozen_scores import FIELDS


ROOT=ENHANCEMENT/'analysis/csi1000-stability-evidence-v2'


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name,expected in manifest['files'].items():assert digest(ROOT/name)==expected,name
    rows=pd.read_csv(ROOT/'all_daily.csv')
    assert rows.groupby('strategy').size().eq(1212).all()
    assert rows.trade_date.max()=='2024-12-31' and rows.missing_weight.max()==0
    assert rows.cash_cny.min()>=0
    previous=rows.groupby('strategy').nav.shift().fillna(1e9)
    cost=rows[['commission_cny','stamp_cny','transfer_cny','half_spread_cny','impact_cny']].sum(axis=1)
    assert (rows.nav-previous-rows.overnight_pnl_cny-rows.intraday_pnl_cny+cost).abs().max()<1e-5
    for filename,control in [('metrics.csv','passive_weekly'),('incremental_old.csv','cost_reference'),
                              ('incremental_previous.csv','smooth_calibrated_cost')]:
        check_metrics(rows,pd.read_csv(ROOT/filename),control)
    check_metrics(pd.read_csv(ROOT/'diagnostics/cost_stress_daily.csv'),
                  pd.read_csv(ROOT/'diagnostics/cost_stress_metrics.csv'),'passive_weekly')
    check_metrics(rows,pd.read_csv(ROOT/'study/official_metrics.csv'),'official')
    audit=pd.read_csv(ROOT/'study/target_audit.csv')
    assert audit.groupby('strategy').size().eq(257).all()
    assert audit.predicted_te.max()<=.008+1e-7 and audit.active_share.max()<=.05+1e-7
    assert audit.loc[audit.strategy.eq('momentum_neutral_cost'),'momentum'].abs().max()<1e-7
    coverage=pd.read_csv(ROOT/'online/coverage.csv')
    assert coverage.signal_date.lt(coverage.trade_date).all()
    assert coverage.maximum_exposure_date.lt(coverage.risk_date).all()
    observed=json.loads((ROOT/'online/blend_observations.json').read_text())
    for o in observed:assert o['trade_date']<o['label_end']<o['available_date']<='2024-12-31'
    weights=pd.read_csv(ROOT/'online/blend_weights.csv')
    for row in weights.itertuples(index=False):
        past=[o for o in observed if o['available_date']<row.label_cutoff]
        w=np.array([getattr(row,k) for k in FIELDS])
        assert row.label_cutoff<row.trade_date and len(past)==row.matured_cross_sections
        assert np.all(w>=0) and np.isclose(w.sum(),1)
        if not past:np.testing.assert_allclose(w,np.ones(4)/4);continue
        assert max(o['available_date'] for o in past)==row.last_label_available<row.label_cutoff
        gram=np.mean([o['gram'] for o in past],axis=0)
        cross=np.mean([o['cross'] for o in past],axis=0)
        # Recover the NNLS scale and independently check primal/dual KKT conditions.
        scale=max(0.,(w@cross)/(w@gram@w))
        gradient=gram@(scale*w)-cross
        assert gradient.min()>-1e-8 and np.abs(scale*w*gradient).max()<1e-8
    verdict=pd.read_csv(ROOT/'acceptance.csv')
    assert not verdict.research_sealed.any() and not verdict.formal_trading_admission.any()
    assert not verdict.independent_frozen_evaluation.any()
    summary=json.loads((ROOT/'summary.json').read_text())
    assert not summary['research_sealed'] and not summary['independent_evaluation_passed']
    semantics=json.loads((ROOT/'score_semantics.json').read_text())
    assert not semantics['defensive_is_independent_model']
    assert semantics['source_runner_matches_fitted_manifest'] and len(semantics['underlying_models'])==3
    contract=json.loads((ENHANCEMENT/'config/frozen-stability-challenger-20261207.json').read_text())
    assert contract['research_evidence_sha256']==digest(ROOT/'manifest.json')
    assert not contract['reserved_period_outcome_access_authorized']
    assert not contract['pristine_independent_holdout_claim']
    print('Stability accounting, paired metrics, NNLS KKT, input timing and non-seal verdict verified')


if __name__=='__main__':main()
