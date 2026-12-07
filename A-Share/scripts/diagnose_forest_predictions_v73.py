"""Compare global and known-liquidity IC without changing any fitted forecast."""
import json,os,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from research_end_to_end_v51 import context,P,task_id
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_forest_objective_v73'


def original_liquid_ic(task):
    label,model,cut=task;c=context();liquidity=np.load(BASE/'liquidity.npy',mmap_mode='r')
    fid=task_id((label,model,'rank','median','2010-01-01',cut,'2025-01-01','core'))
    folder=P/'fits'/fid;r=json.loads((folder/'receipt.json').read_text())
    assert digest(folder/'prediction.npy')==r['prediction_sha256']
    a=np.load(folder/'prediction.npy',mmap_mode='r');first,last=r['first'],r['last'];values=[]
    for sl in c['slices']:
        if sl.start<first or sl.stop>last:continue
        pred=a[sl.start-first:sl.stop-first];y=c['y'][label][sl,0]
        valid=np.isfinite(y)&np.isfinite(liquidity[sl])&(liquidity[sl]>=5e7)
        if valid.sum()>=30 and np.ptp(pred[valid]):values.append(float(np.corrcoef(rankdata(pred[valid]),rankdata(y[valid]))[0,1]))
    return dict(label=label,model=model,pool='broad',recipe='median',cut=cut,
        global_rank_ic=r['result']['rank_ic'],liquid_rank_ic=float(np.nanmean(values)),
        train_rows=r['result']['train_rows'],receipt_sha256=digest(folder/'receipt.json'))


def main():
    fits=json.loads((BASE/'fit_acceptance.json').read_text());assert fits['fits']==60
    context();tasks=[(label,model,f'{cut}-01-01') for label in ['close5d','open5d'] for model in ['rf','extratrees'] for cut in range(2020,2025)]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:rows=list(pool.map(original_liquid_ic,tasks))
    for r in fits['results']:
        label,model,pool,recipe,cut=r['task'];folder=BASE/'fits'/'__'.join(r['task'])
        receipt=json.loads((folder/'receipt.json').read_text());assert digest(folder/'receipt.json')==r['receipt_sha256']
        s=receipt['result'];rows.append(dict(label=label,model=model,pool=pool,recipe=recipe,cut=cut,
            global_rank_ic=s['rank_ic'],liquid_rank_ic=s['liquid_rank_ic'],train_rows=s['train_rows'],receipt_sha256=r['receipt_sha256']))
    f=pd.DataFrame(rows);assert len(f)==80 and not f.duplicated(['label','model','pool','recipe','cut']).any()
    assert np.isfinite(f[['global_rank_ic','liquid_rank_ic']]).all().all()
    baseline=f.loc[f.pool.eq('broad')&f.recipe.eq('median')].set_index(['label','model','cut'])
    summaries=[]
    for (label,pool,recipe),g in f.groupby(['label','pool','recipe']):
        reference=baseline.loc[g.set_index(['label','model','cut']).index].reset_index()
        delta=g.liquid_rank_ic.to_numpy()-reference.liquid_rank_ic.to_numpy()
        row=dict(label=label,pool=pool,recipe=recipe,models_and_folds=len(g),liquid_ic_wins=int((delta>0).sum()),
                 liquid_ic_gain_median=float(np.median(delta)))
        for m in ['global_rank_ic','liquid_rank_ic','train_rows']:
            a=g[m].to_numpy();row.update({m+'_median':float(np.median(a)),m+'_min':float(a.min()),m+'_max':float(a.max())})
        summaries.append(row)
    f.to_csv(BASE/'prediction_comparison.csv',index=False)
    pd.DataFrame(summaries).to_csv(BASE/'prediction_comparison_summary.csv',index=False)
    freeze_plan(BASE/'prediction_comparison_acceptance.json',dict(forecasts=80,holdout_accessed=False,
        source_sha256=digest(__file__),fit_acceptance_sha256=digest(BASE/'fit_acceptance.json'),
        files={n:digest(BASE/n) for n in ['prediction_comparison.csv','prediction_comparison_summary.csv']}))
    print(pd.DataFrame(summaries)[['label','pool','recipe','global_rank_ic_median','liquid_rank_ic_median','liquid_ic_wins']].to_string(index=False))


if __name__=='__main__':main()
