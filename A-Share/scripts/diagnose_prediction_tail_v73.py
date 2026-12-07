"""Posthoc predictor tails: select on known scores before checking future Y.

These are conditional gross five-day label summaries, not executable NAVs.
Missing outcomes are counted, never filled or used to reselect the top stocks.
"""
import json,os,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.long_signal_ablation import symmetric_rank,mix_signal
from quant_research.research_review import digest,freeze_plan
from research_end_to_end_v51 import context,P,task_id

BASE=ROOT/'data/processed/a_share_forest_objective_v73'


def one(task):
    label,pool,recipe,cut=task;c=context();liquidity=np.load(BASE/'liquidity.npy',mmap_mode='r')
    vectors=[];metadata=[]
    for model in ['rf','extratrees']:
        if pool=='broad' and recipe=='median':
            folder=P/'fits'/task_id((label,model,'rank','median','2010-01-01',cut,'2025-01-01','core'))
        else:folder=BASE/'fits'/f'{label}__{model}__{pool}__{recipe}__{cut}'
        r=json.loads((folder/'receipt.json').read_text());vectors.append(np.load(folder/'prediction.npy',mmap_mode='r'));metadata.append(r)
    first,last=metadata[0]['first'],metadata[0]['last'];assert all(r['first']==first and r['last']==last for r in metadata)
    names=c['names'];rows=[]
    for sl in c['slices']:
        if sl.start<first or sl.stop>last:continue
        amount=liquidity[sl];eligible=np.flatnonzero(np.isfinite(amount)&(amount>=5e7))
        if len(eligible)<200:continue
        ranks=[symmetric_rank(v[sl.start-first:sl.stop-first]) for v in vectors]
        x=np.asarray(c['x']['rank'][sl],float);col=lambda n:x[:,names.index(n)]
        q=np.mean([col(n) for n in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']],axis=0)
        risk=np.mean([col(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']],axis=0)
        beta=col('market_beta_60d');y=c['y'][label][sl,0];ids=c['keys'].security_id.iloc[sl].to_numpy()
        for share in [.2,1.]:
            score=mix_signal(ranks,q,risk,beta,model_share=share)
            # Selection precedes any label-availability check.
            order=eligible[np.lexsort((ids[eligible],-score[eligible]))]
            top=order[:200];observed=top[np.isfinite(y[top])]
            if not len(observed):continue
            full=eligible[np.isfinite(y[eligible])]
            rows.append(dict(label=label,pool=pool,recipe=recipe,cut=cut,model_share=share,
                signal_date=str(c['dates'][sl.start])[:10],top200_gross=float(y[observed].mean()),
                broad_gross=float(y[full].mean()),top200_excess=float(y[observed].mean()-y[full].mean()),
                top200_observed_fraction=len(observed)/200,
                top200_positive_fraction=float((y[observed]>0).mean())))
    f=pd.DataFrame(rows);summaries=[]
    for share,g in f.groupby('model_share'):
        summaries.append(dict(label=label,pool=pool,recipe=recipe,cut=cut,model_share=share,
            days=len(g),mean_top200_gross=float(g.top200_gross.mean()),mean_top200_excess=float(g.top200_excess.mean()),
            mean_observed_fraction=float(g.top200_observed_fraction.mean()),mean_positive_fraction=float(g.top200_positive_fraction.mean())))
    return summaries


def main():
    assert json.loads((BASE/'fit_acceptance.json').read_text())['fits']==60
    context();tasks=[(l,p,y,f'{c}-01-01') for l in ['close5d','open5d'] for p,y in [('broad','median'),('broad','rank'),('liquid','median'),('liquid','rank')] for c in range(2020,2025)]
    rows=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:
        for part in pool.map(one,tasks):rows.extend(part)
    f=pd.DataFrame(rows);assert len(f)==80
    f.to_csv(BASE/'predictor_tail_by_fold.csv',index=False)
    f.groupby(['label','pool','recipe','model_share'],as_index=False).median(numeric_only=True).to_csv(BASE/'predictor_tail_summary.csv',index=False)
    freeze_plan(BASE/'predictor_tail_acceptance.json',dict(forecasts=80,posthoc=True,new_backtests=0,holdout_accessed=False,
        select_before_label_mask=True,source_sha256=digest(__file__),
        files={n:digest(BASE/n) for n in ['predictor_tail_by_fold.csv','predictor_tail_summary.csv']}))
    print(pd.read_csv(BASE/'predictor_tail_summary.csv').to_string(index=False))


if __name__=='__main__':main()
