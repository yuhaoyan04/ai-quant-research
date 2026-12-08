"""Verify public data-seal evidence and the separate, still-closed final-test gate."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.data_release import final_test_decision
from index_build.sources import digest
from index_paths import ENHANCEMENT


ROOT=ENHANCEMENT/'analysis/csi1000-clean-data-seal-20261208-v2'


def verify(root):
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['holdout_accessed'] is False
    for name,sha in manifest['files'].items():assert digest(root/name)==sha,name
    data=json.loads((root/'static/receipt.json').read_text())
    orders=json.loads((root/'execution/receipt.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    assert data['research_inputs_sealed'] and summary['research_data_sealed']
    assert not data['formal_trading_admission'] and not summary['production_approved']
    assert orders['all_planned_variants_completed'] and not orders['failed_variants_excluded']
    assert not orders['holdout_accessed'] and not orders['strategy_performance_inspected']
    assert orders['data_component_manifests']==data['component_manifests']==summary['data_component_manifests']
    ranks=pd.read_csv(root/'static/native_rank_audit.csv');labels=pd.read_csv(root/'static/independent_label_audit.csv')
    assert len(ranks)==len(labels)==8 and ranks.year.tolist()==list(range(2017,2025))
    assert ranks.maximum_rank_error.le(1e-7).all()
    assert labels[['maximum_open_error','maximum_close_error']].max().max()<=1e-8
    assert labels.clock_violations.eq(0).all()
    assert ranks.rows.sum()==summary['feature_rows'] and labels.paired_labels.sum()==summary['paired_labels']
    risk=pd.read_csv(root/'static/risk_clock_audit.csv')
    assert risk.rows.sum()==summary['risk_stock_rows'] and risk.violations.eq(0).all()
    assert risk.empirical_specific_rows.add(risk.explicit_specific_prior_rows).eq(risk.rows).all()
    assert data['factor_count']==25 and data['minimum_factor_eigenvalue']>=-1e-12
    assert data['value_style_excluded_for_missing_PIT_proof']
    coverage=pd.read_csv(root/'static/portfolio_coverage.csv')
    assert len(coverage)==257 and coverage.minimum_feature_coverage.min()==summary['minimum_feature_coverage']
    assert coverage.signal_date.lt(coverage.risk_date).all() and coverage.risk_date.lt(coverage.trade_date).all()
    assert coverage.maximum_exposure_date.lt(coverage.risk_date).all()
    quotes=pd.read_csv(root/'static/portfolio_market_quote_audit.csv')
    assert quotes.target_rows.eq(1000).all() and quotes.unverified_target_quotes.eq(0).all()
    fits=pd.read_csv(root/'execution/annual_fit_audit.csv')
    assert len(fits)==20 and fits.groupby(['label','model']).size().eq(5).all()
    assert fits.last_label_known.lt(fits.fit_date).all() and fits.last_feature_available.lt(fits.fit_date).all()
    cutoffs=pd.read_csv(root/'static/training_cutoff_audit.csv').set_index('fit_date')
    assert fits.rows.eq(fits.fit_date.map(cutoffs.rows)).all()
    predictions=pd.read_csv(root/'execution/prediction_audit.csv')
    assert len(predictions)==514 and set(predictions.label)=={'open','close'}
    for col in ['max_feature_available','static_prediction_available_date','rolling_prediction_available_date']:
        assert predictions[col].lt(predictions.trade_date).all(),col
    for label in ['open','close']:
        protocol=json.loads((root/'models'/f'{label}_fit_protocol.json').read_text())
        assert protocol['label_target']==label and protocol['native_v60_inputs']
        assert protocol['dataset_manifest_sha256']==data['component_manifests']['features']
    target=pd.read_csv(root/'execution/target_audit.csv')
    assert target.groupby('strategy').size().eq(257).all() and len(target.strategy.unique())==9
    assert target.predicted_te.max()<=.008+1e-7 and target.active_share.max()<=.05+1e-7
    valuation=pd.read_csv(root/'execution/valuation_coverage.csv')
    assert valuation.groupby('strategy').size().eq(1212).all() and valuation.missing_weight.eq(0).all()
    assert valuation.trade_date.max()=='2024-12-31' and valuation.trade_date.min()=='2020-01-02'
    development=json.loads((ENHANCEMENT/'analysis/csi1000-development-evidence-v3/access_decision.json').read_text())
    decision=final_test_decision(data,development,orders)
    assert decision==json.loads((root/'final_test_gate.json').read_text())
    assert decision['data_release_passed'] and decision['frozen_development_orders_passed']
    assert not decision['current_version_development_passed'] and decision['test_data_remain_sealed']
    stage=json.loads((ENHANCEMENT/'config/research-stage.json').read_text())
    assert stage['data_evidence_sha256']==digest(root/'manifest.json')
    if stage.get('current_development_bundle'):
        current=json.loads((ENHANCEMENT.parent/stage['current_development_bundle']/'decision.json').read_text())
        active_decision=final_test_decision(data,current,orders)
        assert stage['final_test_gate']==active_decision
        decision=active_decision
    else:assert stage['final_test_gate']==decision
    assert not stage['test_access_authorized']
    assert not summary['current_version_strategy_performance_evaluated']
    print('Native data evidence, 20 fitting clocks, all eight frozen variants and sealed final-test gate verified')
    return decision


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,default=ROOT)
    p.add_argument('--require-final-ready',action='store_true');a=p.parse_args()
    result=verify(a.bundle)
    if a.require_final_ready and not result['may_prepare_final_test_protocol']:raise SystemExit(2)
