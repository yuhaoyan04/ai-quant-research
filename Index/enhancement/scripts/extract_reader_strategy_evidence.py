"""Extract frozen selected-strategy public metrics; no price/model/account execution."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-reader-strategy-evidence-20261212-v1'
OUT=ROOT/'analysis'/NAME
MAIN=ROOT/'analysis/csi1000-consensus-portfolios-20261211-v1'
DEV=ROOT/'analysis/csi1000-research-v2-complete-evaluation-20261211-v1'
FINAL=ROOT/'analysis/csi1000-final-evaluation-20261211-v1'
STRATEGY='hgb_mean_fast20'
FIELD_MAP=dict(annual_return='annual_total_return',annual_volatility='annual_total_vol',sharpe_rf0='total_sharpe_zero_rf',
    calmar='total_calmar',geometric_net_excess='geometric_net_active',tracking_error='realized_annual_te',active_sharpe='active_ir',
    annual_one_way_turnover='annual_oneway_turnover',annual_cost_fraction='annual_strategy_cost_fraction')
SOURCES=['study_adjusted_weekly.py','study_causal_alpha.py','research_csi1000_optimizer.py','build_final_quote_supervised_features.py',
    'build_final_quote_models.py','build_alpha_shapes.py','build_final_model_inputs.py','build_price_only_adjusted_risk.py',
    'build_factor_risk.py','build_shape_risk_scales.py','build_fast_shape_risk.py','final_reserved_clock.py','final_reserved_account.py',
    'final_reserved_inputs.py','study_consensus_portfolios.py','study_final_reserved.py','guarded_impact_optimizer.py','consensus_impact_optimizer.py']


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def build():
    if not OUT.exists() or sorted(p.name for p in OUT.iterdir())!=['METHOD.md']:raise FileExistsError('Require new METHOD-only evidence directory')
    inputs={};packages={}
    for source in [MAIN,DEV,FINAL]:
        m=read(source/'manifest.json');packages[source.name]=digest(source/'manifest.json')
        for name in ['metrics.csv']+(['annual.csv'] if source==MAIN else []):
            p=source/name;assert digest(p)==m['files_sha256'][name];inputs[str(p.relative_to(ROOT))]=digest(p)
    audit=ROOT/'analysis/csi1000-research-v2-statistics-audit-20261211-v1/manifest.json'
    a=read(audit);assert a['passed'] and a['evaluation_manifests_sha256'][DEV.name]==packages[DEV.name]
    finalaudit=ROOT/'analysis/csi1000-final-reserved-independent-audit-20261211-v1/manifest.json'
    a=read(finalaudit);assert a['passed'] and a['study_manifest_sha256']==read(FINAL/'manifest.json')['source_manifest_sha256']
    inputs[str(audit.relative_to(ROOT))]=digest(audit);inputs[str(finalaudit.relative_to(ROOT))]=digest(finalaudit)
    original=pd.read_csv(MAIN/'metrics.csv',float_precision='round_trip');original=original.loc[original.strategy.eq(STRATEGY)]
    annual=pd.read_csv(MAIN/'annual.csv',float_precision='round_trip');annual=annual.loc[annual.strategy.eq(STRATEGY)]
    dev=pd.read_csv(DEV/'metrics.csv',float_precision='round_trip');dev=dev.loc[dev.candidate.eq(STRATEGY)].copy()
    final=pd.read_csv(FINAL/'metrics.csv',float_precision='round_trip')
    assert len(dev)==6 and len(final)==3 and len(annual)==5
    error=0.
    for r in dev.itertuples(index=False):
        window='development' if r.window=='full' else r.window
        old=original.loc[original.window.eq(window)];assert len(old)==1;old=old.iloc[0]
        for name,new in FIELD_MAP.items():
            actual=float(old[name]);expected=float(getattr(r,new));error=max(error,abs(actual-expected))
            np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(old.max_drawdown,-r.absolute_max_drawdown,rtol=1e-13,atol=1e-14)
        if r.window!='full':
            ar=annual.loc[annual.window.astype(str).eq(r.window)];assert len(ar)==1
            for col in FIELD_MAP:np.testing.assert_allclose(float(ar[col].iloc[0]),float(old[col]),rtol=0,atol=0)
    fields=['days','first','last','annual_total_return','annual_passive_return','annual_total_vol','total_sharpe_zero_rf',
      'total_calmar','absolute_max_drawdown','passive_max_drawdown','relative_max_drawdown','relative_calmar',
      'active_ir','realized_annual_te','geometric_net_active','cumulative_relative','strategy_fees_cny','passive_fees_cny',
      'annual_strategy_cost_fraction','annual_passive_cost_fraction','annual_oneway_turnover','passive_annual_oneway_turnover',
      'start_nav_cny','end_nav_cny','passive_start_nav_cny','passive_end_nav_cny']
    rows=[]
    for phase,frame in [('development',dev),('frozen_historical_validation',final)]:
        for r in frame.to_dict('records'):
            label=('2020-2024' if phase=='development' else '2025-2026_to_Nov25') if r['window']=='full' else r['window']
            row=dict(strategy=STRATEGY,reference='passive_weekly',phase=phase,window=label,**{f:r[f] for f in fields})
            row['period_total_return']=r['end_nav_cny']/r['start_nav_cny']-1
            row['period_passive_return']=r['passive_end_nav_cny']/r['passive_start_nav_cny']-1
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,mode='x')
    code={str((ROOT/'scripts'/s).relative_to(ROOT)):digest(ROOT/'scripts'/s) for s in SOURCES}
    costs=ROOT.parent/'replication/src/index_build/execution_costs.py';code[str(costs.relative_to(ROOT.parent))]=digest(costs)
    protocol=ROOT/'analysis/csi1000-final-freeze-20261211-v1/protocol.json'
    add=protocol.with_name('calendar-addendum.json')
    inputs[str(protocol.relative_to(ROOT))]=digest(protocol);inputs[str(add.relative_to(ROOT))]=digest(add)
    put(OUT/'receipt.json',dict(passed=True,strategy=STRATEGY,source_packages_sha256=packages,inputs_sha256=inputs,source_code_sha256=code,
      rows=len(rows),development_annual_rows=5,validation_annual_or_YTD_rows=2,maximum_old_development_metric_difference=error,
      decimal_units='All return/risk/cost/turnover rates are decimals; drawdowns are signed negative. Sharpe/IR/Calmar have no percent unit. Fees and NAV are CNY.',
      annualization='252 exchange sessions; each year row is annualized, not necessarily actual calendar-year NAV change. period_total_return is unannualized.',
      strategy_replayed=False,models_fitted=0,raw_quotes_opened=False,new_candidate_reserved_outcomes_accessed=False,
      limitation='Existing development-selected strategy and already completed historical validation only. No new inference, reselection or independent holdout claim.'))
    put(OUT/'manifest.json',dict(passed=True,source_sha256=digest(Path(__file__)),files_sha256={p.name:digest(p) for p in OUT.iterdir()}))
    print('PASS reader evidence extraction '+digest(OUT/'manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:
        m=read(OUT/'manifest.json');assert m['passed'] and m['source_sha256']==digest(Path(__file__))
        for p,h in m['files_sha256'].items():assert digest(OUT/p)==h
        print('PASS reader evidence receipts')
    else:build()
