"""Same V93 rule protocol; materialize slices so both labels consume every day.

The original generator-exhaustion failure stays archived without any account.
"""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.close1d_baselines import daily_slices
from quant_research.research_review import freeze_plan
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_conditional_rules_v94';D=ROOT/'data/processed/a_share_conditional_domain_v91'
P=ROOT/'data/processed/a_share_research_v81';F=ROOT/'data/processed/a_share_research_v82'
FACTORS=['momentum_5d','momentum_20d','skipped_momentum_60d_skip5','risk_adjusted_momentum_120d','market_relative_momentum_60d',
    'turnover_surprise_20d','amihud_20d','amount_close_location_20d','overnight_variance_share_20d']


def fit_weights(dates,known,ic,cut,start):
    mask=(dates>=np.datetime64(start))&(dates<np.datetime64(cut))&~np.isnat(known)&(known<np.datetime64(cut))
    require(mask.any(),'No mature conditional IC history')
    v=ic[mask];count=np.isfinite(v).sum(0);mean=np.nansum(v,axis=0)/np.maximum(count,1)
    equal=np.sign(mean);equal/=max(float(abs(equal).sum()),1e-30)
    weighted=mean/max(float(abs(mean).sum()),1e-30)
    return dict(mean_ic=mean.tolist(),equal=equal.tolist(),ic=weighted.tolist(),valid_days=count.tolist(),
        start=start,cutoff_exclusive=cut,last_label_known=str(known[mask].max()))


def main():
    B.mkdir(parents=True,exist_ok=True);names=json.loads((F/'inputs/manifest.json').read_text())['factor_columns'];cols=[names.index(n) for n in FACTORS]
    files=[Path(__file__),P/'inputs/keys.parquet',P/'inputs/close5d.npy',P/'inputs/open5d.npy',F/'inputs/rank.npy',D/'research_domain.npy',D/'development_domain.npy']
    freeze_plan(B/'plan.json',dict(previous_preparation_attempt_sha256=sha256(ROOT/'data/processed/a_share_conditional_rules_v93/plan.json'),inputs={str(p.relative_to(ROOT)):sha256(p) for p in files},factors=FACTORS,
        pool='Same ex-ante600 style/native-liquidity domain as CatBoost/Ridge.',
        fitting='Date-equal mean conditional RankIC; directions and IC weights use only training known_date<cutoff.',
        recent5='Fixed trailing5calendar years before each cut; no online refitting during its test interval.',
        contrasts=['control','pool_reference','equal_rule','ic_rule','recent5_ic_rule','hybrid_ic_rule'],
        branch_weight=.2,hybrid_weights=[.1,.1],cuts=list(range(2020,2026)),labels=['close5d','open5d'],
        expected_accounts=72,post2025_labels_fit=False,observed_development=True,independent_validation=False))
    keys=pd.read_parquet(P/'inputs/keys.parquet');date=keys.trade_date.to_numpy('datetime64[ns]');known=keys.known5.to_numpy('datetime64[ns]')
    X=np.load(F/'inputs/rank.npy',mmap_mode='r');domain=np.load(D/'research_domain.npy',mmap_mode='r');slices=list(daily_slices(date))
    output={};tables=[]
    for label in ['close5d','open5d']:
        y=np.load(P/f'inputs/{label}.npy',mmap_mode='r')[:,0];dd=[];kk=[];ics=[]
        for sl in slices:
            valid=domain[sl]&np.isfinite(y[sl])&~np.isnat(known[sl]);n=int(valid.sum())
            if n<30:continue
            k=known[sl][valid];require(len(np.unique(k))==1,'Mixed IC maturity date')
            x=np.asarray(X[sl][:,cols][valid],float);rx=rankdata(x,axis=0);rx-=rx.mean(0);ry=rankdata(y[sl][valid]);ry-=ry.mean()
            denom=np.sqrt(np.sum(rx*rx,axis=0)*np.sum(ry*ry));v=np.divide(rx.T@ry,denom,out=np.full(len(cols),np.nan),where=denom>0)
            dd.append(date[sl.start]);kk.append(k[0]);ics.append(v)
        dd=np.array(dd);kk=np.array(kk);ics=np.array(ics)
        np.savez(B/f'{label}_daily_ic.npz',date=dd,known=kk,ic=ics)
        for year in range(2020,2026):
            cut=f'{year}-01-01';records={}
            for kind,start in [('all','2010-01-01'),('recent5',f'{year-5}-01-01')]:
                records[kind]=fit_weights(dd,kk,ics,cut,start)
                for j,n in enumerate(FACTORS):tables.append(dict(label=label,cut=year,window=kind,factor=n,mean_ic=records[kind]['mean_ic'][j],weight=records[kind]['ic'][j],days=records[kind]['valid_days'][j]))
            output[label+'__'+str(year)]=records
    save(B/'weights.json',output);pd.DataFrame(tables).to_csv(B/'training_weights.csv',index=False)
    save(B/'fit_acceptance.json',dict(status='PASS',models=24,factors=FACTORS,source_sha256=sha256(__file__),post2025_label_fit=False,
        weights_sha256=sha256(B/'weights.json'),source_plan_sha256=sha256(B/'plan.json')))
    print('Conditional factor rules fitted with mature labels only',flush=True)


if __name__=='__main__':main()
