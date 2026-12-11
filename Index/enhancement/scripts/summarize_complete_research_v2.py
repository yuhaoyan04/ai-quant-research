"""Combine three registered development batches; retain nested families and all negatives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_v2_statistics_core import contrasts, information_ratio
from summarize_final_reserved import metrics
from summarize_research_v2 import NEW as FIRST_NEW, FIRST_EIGHT, PASSIVE, OLD
from index_paths import ENHANCEMENT as ROOT

FIRST=ROOT/'analysis/csi1000-research-v2-portfolios-20261211-v1'
PRIOR=ROOT/'analysis/csi1000-research-v2-prior-portfolios-20261211-v1'
RISK=ROOT/'analysis/csi1000-research-v2-ownrisk-portfolios-20261211-v1'
OUT=ROOT/'analysis/csi1000-research-v2-complete-evaluation-20261211-v1'
PRIOR_NEW=FIRST_NEW+['N9','N10','N11']
NEW=PRIOR_NEW+['N1_ownrisk20']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_package(path):
    m=json.loads((path/'manifest.json').read_text());assert m['passed']
    for n,h in m['files_sha256'].items():assert sha(path/n)==h,n
    return m


def build():
    for p in [FIRST,PRIOR,RISK]:verify_package(p)
    d=pd.read_csv(FIRST/'daily.csv',float_precision='round_trip')
    extra=pd.read_csv(PRIOR/'daily.csv',float_precision='round_trip')
    for arm in [PASSIVE,OLD]:
        a=d.loc[d.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        b=extra.loc[extra.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b[a.columns],check_exact=True)
    d=pd.concat([d,extra.loc[extra.strategy.isin(['N9','N10','N11'])]],ignore_index=True)
    risk_extra=pd.read_csv(RISK/'daily.csv',float_precision='round_trip')
    for arm in [PASSIVE,OLD]:
        a=d.loc[d.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        b=risk_extra.loc[risk_extra.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b[a.columns],check_exact=True)
    d=pd.concat([d,risk_extra.loc[risk_extra.strategy.eq('N1_ownrisk20')]],ignore_index=True)
    returns=d.pivot(index='trade_date',columns='strategy',values='net_return').sort_index()
    assert len(returns)==1212 and set(returns)==set([PASSIVE,OLD,*NEW]) and not returns.isna().any(axis=None)
    assert returns.index[-1]=='2024-12-31'
    groups={a:g.sort_values('trade_date').reset_index(drop=True) for a,g in d.groupby('strategy')}
    records=[];risk=[];passive=groups[PASSIVE]
    for arm in [OLD,*NEW]:
        s=groups[arm];assert s.trade_date.equals(passive.trade_date)
        for window in ['full','2020','2021','2022','2023','2024']:
            mask=np.ones(len(s),bool) if window=='full' else s.trade_date.str.startswith(window)
            x,b=s.loc[mask].reset_index(drop=True),passive.loc[mask].reset_index(drop=True)
            with np.errstate(invalid='ignore',divide='ignore'):m=metrics(x,b)
            m['active_ir']=float(information_ratio(x.net_return.to_numpy()-b.net_return.to_numpy()))
            records.append(dict(candidate=arm,window=window,**m))
        active=s.net_return-passive.net_return
        for span in [20,252]:
            risk.append(pd.DataFrame(dict(candidate=arm,trade_date=s.trade_date,window=span,
                realized_te=active.rolling(span,min_periods=span).std()*np.sqrt(252))))
    paired=[]
    for block in [20,60]:
        paired.extend(contrasts(returns,NEW,PASSIVE,[OLD,PASSIVE],
            {'complete':NEW,'prior':PRIOR_NEW,'first':FIRST_NEW,'original':FIRST_EIGHT},block))
    matched=[]
    for block in [20,60]:
        matched.extend(contrasts(returns,['N1_ownrisk20'],PASSIVE,['N1'],{'matched_risk':['N1_ownrisk20']},block))
    if OUT.exists():raise FileExistsError('Immutable combined evaluation destination exists')
    OUT.mkdir(parents=True)
    d.sort_values(['trade_date','strategy']).to_csv(OUT/'daily.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(matched).to_csv(OUT/'matched_risk.csv',index=False)
    r=pd.concat(risk,ignore_index=True);r.to_csv(OUT/'realized_risk.csv',index=False)
    dec=pd.concat([pd.read_csv(FIRST/'decisions.csv'),pd.read_csv(PRIOR/'decisions.csv').query('strategy in ["N9","N10","N11"]')],ignore_index=True)
    dec=pd.concat([dec,pd.read_csv(RISK/'decisions.csv').query('strategy=="N1_ownrisk20"')],ignore_index=True)
    flags=['used_risk_breach','base_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
    full=pd.DataFrame(records).query('window=="full"').set_index('candidate');gates=[]
    for arm in NEW:
        q=dec.loc[dec.strategy.eq(arm)];assert len(q)==257
        m=full.loc[arm];roll=r.loc[r.candidate.eq(arm)&r.window.eq(252),'realized_te']
        counts={c:int(q[c].sum()) for c in flags}
        numeric=dict(ir_at_least2=bool(m.active_ir>=2),positive_net=bool(m.geometric_net_active>0),
            actual_te_within008=bool(m.realized_annual_te<=.008),max252_within008=bool(roll.max()<=.008),no_outer_flags=not any(counts.values()),all_years_positive=all(v['geometric_net_active']>0 for v in records if v['candidate']==arm and v['window']!='full'))
        tests=[v for v in paired if v['candidate']==arm and v['reference']==OLD]
        robust=all(v['net_increment_ci_low']>0 and v['holm28_net']<.05 for v in tests)
        gates.append(dict(candidate=arm,numeric_target_met=all(numeric.values()),**numeric,max252=float(roll.max()),
            outer_counts=counts,robust_net_increment_to_old_mean=robust,independent_holdout_validated=False))
    summary=dict(development_only=True,days=1212,accounts=16,new_accounts=14,paired_per_block=28,
        original_families_preserved=[26,20,16],matched_risk_post_first_development_hypothesis=True,source_manifest_sha256={p.name:sha(p/'manifest.json') for p in [FIRST,PRIOR,RISK]},
        gates=gates,independent_holdout_available=False,pristine_sample_claim=False,formal_trading_admission=False,
        confidence='Non-pivotal centered paired block approximation; unadjusted percentile CIs; Holm per metric per block does not erase old cross-round research selection.')
    with (OUT/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False);f.write('\n')
    manifest=dict(passed=True,source_sha256=sha(Path(__file__)),statistics_core_sha256=sha(Path(__file__).with_name('research_v2_statistics_core.py')),
        files_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
    with (OUT/'manifest.json').open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(full[['active_ir','geometric_net_active','realized_annual_te']].to_string())


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();build()
