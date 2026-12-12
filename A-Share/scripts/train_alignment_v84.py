"""Registered liquid-universe, robust-loss and ex-ante-cost CatBoost contrasts."""
import argparse,json,multiprocessing,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.local_cache_v82 import local_copy
from quant_research.model_audit_v76 import equal_date_weights
from quant_research.training_alignment_v84 import VARIANTS,eligible,centered_cost,training_mask,target,parameters,array_digest
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_research_v84'
PARENT=ROOT/'data/processed/a_share_research_v83'
CONTROL=ROOT/'data/processed/a_share_research_v82'
DATA=ROOT/'data/processed/a_share_research_v81'
PARENT_SHA='f22bababa39cec9d5fd31dd0b951311a021d8e0d4661c574cf6bc2ee4dbd1015'
C={}


def task_id(t):return f'{t["label"]}__{t["cut"][:4]}__{t["variant"]}'
def tasks():return [dict(label=l,cut=f'{year}-01-01',variant=v) for l in ['close5d','open5d'] for year in range(2020,2025) for v in VARIANTS]


def register():
    require(sha256(PARENT/'delivery_release.json')==PARENT_SHA,'Parent release changed')
    original=json.loads((PARENT/'delivery_release.json').read_text())['files'];files={}
    paths=[CONTROL/'inputs/manifest.json',CONTROL/'inputs/rank.npy',DATA/'inputs/keys.parquet']
    paths += [DATA/f'inputs/{k}.npy' for k in ['raw','rank','z','close5d','open5d']]
    paths += [DATA/f'daily/year={year}/data.parquet' for year in range(2010,2025)]
    for label in ['close5d','open5d']:
        for year in range(2020,2025):
            folder=CONTROL/f'fits/{label}__{year}__full__catboost__rank__median__tree'
            paths += [folder/'receipt.json',folder/'prediction.npy']
    for p in paths:
        name=str(p.relative_to(ROOT));require(name in original,'Unsealed source '+name);files[name]=original[name]
    for name in ['scripts/train_alignment_v84.py','scripts/audit_alignment_v84.py','scripts/replay_alignment_v84.py',
                 'scripts/analyze_alignment_v84.py','src/quant_research/training_alignment_v84.py']:
        files[name]=sha256(ROOT/name)
    templates=[s for s in json.loads((PARENT/'plan.json').read_text())['specs'] if s['variant83']=='control']
    require(len(templates)==10,'Missing paired controls')
    specs=[dict(s,variant84=v,variant83='alignment84_'+v,id=f'alignment84__{s["label"]}__{s["cut"][:4]}__{v}') for s in templates for v in ['control']+VARIANTS]
    plan=dict(tasks=tasks(),specs=specs,implementation_and_forecast_files=files,parent_sha256=PARENT_SHA,
        declared_before_new_outcomes=True,holdout_accessed=False,research_end_exclusive='2025-01-01',
        liquidity='Unimputed signal-day ADV20>=50m and finite positive sigma20; unknown native liquidity excluded. All prediction rows retained.',
        maturity='Signal and known5 strictly before cut; same finite raw Y mask across three treatments; known5=t+7.',
        loss='CatBoost240/depth6/eta.04/L2=100/Bernoulli.75/seed42/4threads, equal-date weights; no eval_set/early stopping.',
        target='Original full-cross-section median Y; cost recipe subtracts cross-section-centered sigma20*sqrt(500000/ADV20), sigma clipped .005,.15. Proxy is a learning objective, not a second ledger cost.',
        gate='Same V83 gate: both labels median Sharpe +.02, paired median positive, >=4/5 wins, worst DD and median CAGR no worse, every mean gross>=90%, median gross decline<=1pp.',
        selection='Highest minimum cross-label median Sharpe among admitted; otherwise retain full_catboost. All6 candidate-label comparisons reported, not independent validation.')
    freeze_plan(B/'plan.json',plan);return plan


def prepare():
    if (B/'preparation_acceptance.json').exists():
        r=json.loads((B/'preparation_acceptance.json').read_text());verify_files(B,r['files']);return
    plan=json.loads((B/'plan.json').read_text());keys=pd.read_parquet(DATA/'inputs/keys.parquet');n=len(keys)
    liquidity=np.empty((n,2),float);sources={}
    for year in range(2010,2025):
        p=DATA/f'daily/year={year}/data.parquet';h=plan['implementation_and_forecast_files'][str(p.relative_to(ROOT))]
        require(sha256(p)==h,'Native factors changed');sources[str(p.relative_to(ROOT))]=h
        f=pd.read_parquet(p,columns=['trade_date','security_id','amount_mean_20d','volatility_20d'])
        ix=np.flatnonzero(keys.trade_date.dt.year.to_numpy()==year)
        k=keys.iloc[ix][['trade_date','security_id']]
        g=k.merge(f,on=['trade_date','security_id'],how='left',validate='one_to_one',sort=False,indicator=True)
        require(g['_merge'].eq('both').all(),'Missing native factor row')
        require(g[['trade_date','security_id']].equals(k.reset_index(drop=True)),'Native factor/key order differs')
        liquidity[ix]=g[['amount_mean_20d','volatility_20d']].to_numpy(float)
    dates=keys.trade_date.to_numpy('datetime64[ns]');cuts=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1,n]
    slices=[slice(a,b) for a,b in zip(cuts[:-1],cuts[1:])];ok=eligible(*liquidity.T)
    cost=centered_cost(*liquidity.T,slices)
    np.save(B/'liquidity.npy',liquidity);np.save(B/'eligible.npy',ok);np.save(B/'centered_cost.npy',cost)
    freeze_plan(B/'preparation_sources.json',dict(files=sources,plan_sha256=sha256(B/'plan.json')))
    save(B/'preparation_acceptance.json',dict(status='PASS',rows=n,eligible=int(ok.sum()),
        eligible_fraction=float(ok.mean()),source_sha256=sha256(__file__),
        files={p.name:sha256(p) for p in [B/'liquidity.npy',B/'eligible.npy',B/'centered_cost.npy',B/'preparation_sources.json']}))
    print('Native-liquidity preparation',n,int(ok.sum()),flush=True)


def context():
    if not C:
        plan=json.loads((B/'plan.json').read_text());deps=plan['implementation_and_forecast_files'];r=json.loads((B/'preparation_acceptance.json').read_text())
        keys=pd.read_parquet(DATA/'inputs/keys.parquet');d=keys.trade_date.to_numpy('datetime64[ns]')
        require(d.max()<np.datetime64('2025-01-01'),'Research boundary')
        cuts=np.r_[0,np.flatnonzero(d[1:]!=d[:-1])+1,len(d)]
        load=lambda p:np.load(local_copy(p,deps[str(p.relative_to(ROOT))]),mmap_mode='r')
        own=lambda name:np.load(local_copy(B/name,r['files'][name]),mmap_mode='r')
        C.update(keys=keys,dates=d,known=keys.known5.to_numpy('datetime64[ns]'),rank=load(CONTROL/'inputs/rank.npy'),
            y={l:load(DATA/f'inputs/{l}.npy') for l in ['close5d','open5d']},
            liquid=own('eligible.npy'),liquidity=own('liquidity.npy'),cost=own('centered_cost.npy'),slices=[slice(a,b) for a,b in zip(cuts[:-1],cuts[1:])])
    return C


def one(t):
    c=context();folder=B/'fits'/task_id(t);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'receipt.json').exists():
        r=json.loads((folder/'receipt.json').read_text());verify_files(folder,r['files'],workers=1);require(r['task']==t and r['source_sha256']==sha256(__file__),'Fit contract changed');return r
    from catboost import CatBoostRegressor
    y=c['y'][t['label']];mask=training_mask(c['dates'],c['known'],y[:,0],c['liquid'],t['cut']);ix=np.flatnonzero(mask)
    require(len(ix)>100000 and c['known'][ix].max()<np.datetime64(t['cut']),'Bad/mature training population')
    yy=target(y[ix,1],c['cost'][ix],t['variant']).astype('float32');weights=equal_date_weights(c['dates'][ix])
    require(np.isfinite(yy).all(),'Invalid training target');first=int(np.searchsorted(c['dates'],np.datetime64(t['cut'])));last=len(c['dates'])
    tic=time.monotonic();params=parameters(t['variant']);model=CatBoostRegressor(**params)
    with threadpool_limits(limits=4):
        model.fit(np.asarray(c['rank'][ix]),yy,sample_weight=weights)
        pred=np.empty(last-first,dtype='float32')
        for start in range(first,last,100000):
            end=min(start+100000,last);pred[start-first:end-first]=model.predict(c['rank'][start:end])
    require(np.isfinite(pred).all(),'Invalid complete-universe forecast')
    np.save(folder/'prediction.npy',pred);joblib.dump(model,folder/'model.joblib')
    # Actual target/weight identities, not just the intended YAML recipe.
    np.save(folder/'training_indices.npy',ix)
    daily=[]
    from scipy.stats import rankdata
    for s in c['slices']:
        if s.start<first:continue
        pp=pred[s.start-first:s.stop-first];valid=np.isfinite(y[s,0]);liquid=valid&c['liquid'][s]
        corr=lambda m:float(np.corrcoef(rankdata(pp[m]),rankdata(y[s,0][m]))[0,1]) if m.sum()>=30 and np.ptp(pp[m])>0 else None
        daily.append(dict(date=str(c['dates'][s.start])[:10],full_ic=corr(valid),liquid_ic=corr(liquid),predicted=s.stop-s.start,valid=int(valid.sum()),liquid_valid=int(liquid.sum())))
    pd.DataFrame(daily).to_csv(folder/'daily_ic.csv',index=False)
    result=dict(task=t,first=first,last=last,train_rows=len(ix),last_known=str(c['known'][ix].max()),
        target_sha256=array_digest(yy),weights_sha256=array_digest(weights),parameters=params,
        last_train_metric=model.get_evals_result()['learn'],seconds=time.monotonic()-tic,
        source_sha256=sha256(__file__),plan_sha256=sha256(B/'plan.json'),preparation_sha256=sha256(B/'preparation_acceptance.json'),
        holdout_accessed=False,files={p.name:sha256(p) for p in folder.iterdir() if p.name!='receipt.json'})
    save(folder/'receipt.json',result);print('Fit',task_id(t),len(ix),round(result['seconds']),flush=True);return result


def main(workers=15,register_only=False):
    B.mkdir(parents=True,exist_ok=True);plan=register()
    if register_only:return
    prepare();context()
    freeze_plan(B/'fit_plan.json',dict(tasks=plan['tasks'],plan_sha256=sha256(B/'plan.json'),preparation_sha256=sha256(B/'preparation_acceptance.json')))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,t) for t in plan['tasks']]):
            rows.append(f.result());save(B/'fit_progress.json',dict(completed=len(rows),planned=30))
    save(B/'fit_acceptance.json',dict(status='PASS',models=30,results=rows,source_sha256=sha256(__file__),holdout_accessed=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=15);p.add_argument('--register-only',action='store_true');a=p.parse_args();main(a.workers,a.register_only)
