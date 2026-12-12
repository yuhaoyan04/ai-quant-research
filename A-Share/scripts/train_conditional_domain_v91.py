"""Point-in-time defensive candidate-domain training; no future-Y pool filter.

Same 279 X columns, global RankX, median Y, CatBoost and date weights. Only the
training/prediction domain changes. All five historical cutoffs plus2025 are fit.
"""
import json,time,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,joblib,yaml
from catboost import CatBoostRegressor
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.close1d_baselines import daily_slices
from quant_research.model_audit_v76 import training_rows,equal_date_weights
from quant_research.local_cache_v82 import local_copy
from build_factors_v82 import save
from prepare_development_v89 import design

B=ROOT/'data/processed/a_share_conditional_domain_v91';P=ROOT/'data/processed/a_share_research_v81'
F=ROOT/'data/processed/a_share_research_v82';S=ROOT/'data/processed/a_share_final_evaluation_v88';C={}


def domain(rank,names,keys,eligible):
    """Top600 known style priors among native-liquid stocks; stable-ID tie break."""
    out=np.zeros(len(keys),bool);date=keys.trade_date.to_numpy();rows=[]
    for sl in daily_slices(date):
        # design's model column is deliberately unused for pool selection.
        x=design(np.zeros(sl.stop-sl.start),rank[sl],names)
        score=.25*x[:,1]-.25*x[:,2]-.30*x[:,3]
        ix=np.flatnonzero(eligible[sl]);ids=keys.security_id.iloc[sl].to_numpy()
        order=np.lexsort((ids[ix],-score[ix]));chosen=ix[order[:600]];out[sl.start+chosen]=True
        rows.append(dict(trade_date=str(pd.Timestamp(date[sl.start]).date()),eligible=len(ix),chosen=len(chosen)))
    return out,rows


def prepare():
    B.mkdir(parents=True,exist_ok=True)
    source=[P/'inputs/keys.parquet',F/'inputs/rank.npy',F/'inputs/manifest.json',S/'inputs/keys.parquet',S/'inputs/rank.npy',
        ROOT/'data/processed/a_share_research_v84/eligible.npy',P/'inputs/close5d.npy',P/'inputs/open5d.npy',
        ROOT/'config/final_evaluation_v88.yaml',ROOT/'config/development_v89.yaml',Path(__file__)]
    source += [S/f'daily/year={year}/data.parquet' for year in [2025,2026]]
    tasks=[dict(label=l,cut=year) for l in ['close5d','open5d'] for year in range(2020,2026)]
    freeze_plan(B/'plan.json',dict(tasks=tasks,inputs={str(p.relative_to(ROOT)):sha256(p) for p in source},
        pool='Top600 signal-day .25quality-.25risk-.30beta among raw ADV20>=50m and sigma20>0; no Y input.',
        training='Same whole-market RankX and median Y. Only domain changes. No test early stopping or parameter search.',
        contrasts=['reference_all','reference_same_pool','retrained_same_pool','retrained_same_pool_full_cov'],
        model_parameters=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text())['model_parameters'],
        purge='Signal date and label known date strictly before each model cut.',
        comparisons=60,research_cuts=[2020,2021,2022,2023,2024],observed_development_cut=2025,
        no_independent_holdout=True,all_trials_retained=True,post2025_labels_fit=False))
    names=json.loads((F/'inputs/manifest.json').read_text())['factor_columns'];keys=pd.read_parquet(P/'inputs/keys.parquet')
    mask,counts=domain(np.load(F/'inputs/rank.npy',mmap_mode='r'),names,keys,np.load(ROOT/'data/processed/a_share_research_v84/eligible.npy',mmap_mode='r'))
    np.save(B/'research_domain.npy',mask);pd.DataFrame(counts).to_csv(B/'research_pool_sizes.csv',index=False)
    future=pd.read_parquet(S/'inputs/keys.parquet');raw=pd.concat([pd.read_parquet(S/f'daily/year={y}/data.parquet',
        columns=['security_id','trade_date','amount_mean_20d','volatility_20d']) for y in [2025,2026]],ignore_index=True)
    f=future[['security_id','trade_date']].merge(raw,on=['security_id','trade_date'],how='left',validate='one_to_one')
    liquid=np.isfinite(f.amount_mean_20d)&(f.amount_mean_20d>=5e7)&np.isfinite(f.volatility_20d)&(f.volatility_20d>0)
    fm,counts=domain(np.load(S/'inputs/rank.npy',mmap_mode='r'),names,future,liquid.to_numpy());np.save(B/'development_domain.npy',fm)
    pd.DataFrame(counts).to_csv(B/'development_pool_sizes.csv',index=False)
    save(B/'preparation_acceptance.json',dict(status='PASS',research_domain=int(mask.sum()),development_domain=int(fm.sum()),
        no_target_used_in_pool=True,source_sha256=sha256(__file__),files={p.name:sha256(p) for p in [B/'research_domain.npy',B/'development_domain.npy']}))
    print('DOMAIN PREPARED',mask.sum(),fm.sum(),flush=True)


def one(task):
    label,year=task['label'],task['cut'];cut=f'{year}-01-01';folder=B/f'fits/{label}__{year}';folder.mkdir(parents=True,exist_ok=True)
    require(not (folder/'receipt.json').exists(),'Fit already exists; no silent retraining')
    ix=training_rows(C['dates'],C['known'],C[label][:,0],'2010-01-01',cut);ix=ix[C['domain'][ix]]
    require(len(ix)>100000 and C['known'][ix].max()<np.datetime64(cut),'Training maturity/domain error')
    params=json.loads((B/'plan.json').read_text())['model_parameters'];model=CatBoostRegressor(**params);started=time.monotonic()
    model.fit(np.asarray(C['x'][ix],np.float32),C[label][ix,1],sample_weight=equal_date_weights(C['dates'][ix]))
    joblib.dump(model,folder/'model.joblib');first=int(np.searchsorted(C['dates'],np.datetime64(cut)))
    x=C['future'] if year==2025 else C['x'][first:];pred=np.empty(len(x),dtype='float32')
    for j in range(0,len(x),100000):pred[j:j+100000]=model.predict(x[j:j+100000])
    require(np.isfinite(pred).all(),'Nonfinite conditional forecast');np.save(folder/'prediction.npy',pred);np.save(folder/'training_indices.npy',ix)
    sample=ix[::max(1,len(ix)//1000)];np.savez(folder/'training_smoke.npz',indices=sample,prediction=model.predict(C['x'][sample]))
    receipt=dict(task=task,parameters=params,train_rows=len(ix),first=0 if year==2025 else first,last=len(x) if year==2025 else len(C['dates']),
        last_known=str(C['known'][ix].max()),cutoff_exclusive=cut,feature_count=279,x='rank',target='median',
        domain_sha256=sha256(B/'research_domain.npy'),plan_sha256=sha256(B/'plan.json'),source_sha256=sha256(__file__),
        post2025_labels_used=False,early_stopping=False,seconds=time.monotonic()-started,
        files={p.name:sha256(p) for p in folder.iterdir() if p.name!='receipt.json'})
    freeze_plan(folder/'receipt.json',receipt);print('CONDITIONAL FIT',label,year,len(ix),receipt['seconds'],flush=True);return receipt


def main():
    prepare();keys=pd.read_parquet(P/'inputs/keys.parquet');C.update(dates=keys.trade_date.to_numpy('datetime64[ns]'),known=keys.known5.to_numpy('datetime64[ns]'),
        domain=np.load(B/'research_domain.npy',mmap_mode='r'),x=np.load(local_copy(F/'inputs/rank.npy',sha256(F/'inputs/rank.npy')),mmap_mode='r'),future=np.load(S/'inputs/rank.npy',mmap_mode='r'))
    for label in ['close5d','open5d']:C[label]=np.load(P/f'inputs/{label}.npy',mmap_mode='r')
    tasks=json.loads((B/'plan.json').read_text())['tasks'];tasks=sorted(tasks,key=lambda t:(-t['cut'],t['label']))
    rows=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,t) for t in tasks]):
            rows.append(f.result());save(B/'fit_progress.json',dict(completed=len(rows),planned=len(tasks)))
    save(B/'fit_acceptance.json',dict(status='PASS',models=rows,post2025_label_fit=False))


if __name__=='__main__':main()
