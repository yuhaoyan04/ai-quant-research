"""Sixty full research-only fits for liquidity training pools and rank-MSE targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import json,multiprocessing,os,time,traceback
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import joblib,numpy as np,pandas as pd,yaml
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.forest_objective import training_indices,recipe_column,date_equal_weights
from quant_research.research_boundary import require_sealed_research_policy,assert_research_dates
from quant_research.research_review import digest,freeze_plan,verify_cached_bundle
from research_end_to_end_v51 import context,P as PARENT,tree_model,DATA
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_forest_objective_v73'
CONFIG=ROOT/'config/forest_objective_v73.yaml'
CFG=None


def task_name(task): return '__'.join(map(str,task))



def prepare_liquidity(c):
    BASE.mkdir(parents=True,exist_ok=True)
    file=BASE/'liquidity.npy';lineage=BASE/'liquidity_lineage.json'
    if file.exists() and lineage.exists():
        previous=json.loads(lineage.read_text())
        assert previous['keys_sha256']==digest(PARENT/'inputs/keys.parquet')
        assert previous['array_sha256']==digest(file)
        return
    values=np.full(len(c['keys']),np.nan,dtype='float64');sources={}
    for year in range(2010,2025):
        indices=np.flatnonzero((c['dates']>=np.datetime64(f'{year}-01-01'))&(c['dates']<np.datetime64(f'{year+1}-01-01')))
        source=DATA/f'daily/year={year}/data.parquet'
        frame=pd.read_parquet(source,columns=['security_id','trade_date','amount_mean_20d'])
        frame.trade_date=pd.to_datetime(frame.trade_date)
        keys=c['keys'].iloc[indices][['security_id','trade_date']].copy();keys.trade_date=pd.to_datetime(keys.trade_date)
        joined=keys.merge(frame,on=['security_id','trade_date'],how='left',sort=False,validate='one_to_one')
        assert len(joined)==len(indices)
        values[indices]=pd.to_numeric(joined.amount_mean_20d,errors='coerce').to_numpy(float)
        sources[str(source.relative_to(ROOT))]=digest(source)
    np.save(file,values)
    freeze_plan(lineage,dict(sources=sources,keys_sha256=digest(PARENT/'inputs/keys.parquet'),array_sha256=digest(file),
        rows=len(values),finite_rows=int(np.isfinite(values).sum()),imputation=False,as_of='signal_day_close',
        eligible_rows=int((np.isfinite(values)&(values>=5e7)).sum()),holdout_accessed=False))

def fit_one(task):
    label,model_name,pool,recipe,cut=task;out=BASE/'fits'/task_name(task);out.mkdir(parents=True,exist_ok=True)
    if (out/'receipt.json').exists():
        r=json.loads((out/'receipt.json').read_text());verify_cached_bundle(out,r)
        assert r['task']==list(task) and r['plan_sha256']==digest(BASE/'fit_plan.json')
        return r['result']
    c=context();cols=np.arange(len(c['names']));liquidity=np.load(BASE/'liquidity.npy',mmap_mode='r')
    idx=training_indices(c['dates'],c['known'],c['y'][label][:,0],'2010-01-01',cut,pool=pool,liquidity=liquidity)
    first,last=np.searchsorted(c['dates'],np.array([cut,'2025-01-01'],dtype='datetime64[ns]'))
    assert len(cols)==61 and len(idx)>0
    assert (c['known'][idx]<np.datetime64(cut)).all()
    model=tree_model(model_name).set_params(n_jobs=CFG['training']['threads_per_fit'])
    write_json(out/'progress.json',dict(phase='loading',started_utc=datetime.now(timezone.utc).isoformat(),
        train_rows=len(idx),columns=len(cols),parameters=model.get_params()))
    tic=time.monotonic();x=np.empty((len(idx),len(cols)),dtype='float32')
    for a in range(0,len(idx),100000):
        values=c['x']['rank'][idx[a:a+100000]][:,cols]
        assert np.isfinite(values).all();x[a:a+len(values)]=values
    y=np.asarray(c['y'][label][idx,recipe_column(recipe)],dtype='float32');assert np.isfinite(y).all()
    w=date_equal_weights(c['dates'][idx])
    write_json(out/'progress.json',dict(phase='fitting',started_utc=datetime.now(timezone.utc).isoformat(),
        train_rows=len(idx),columns=len(cols),loading_seconds=time.monotonic()-tic))
    print('Fitting',task_name(task),len(idx),'rows',len(cols),'columns',flush=True)
    with threadpool_limits(limits=CFG['training']['threads_per_fit']):
        model.fit(x,y,sample_weight=w)
        del x,y,w
        write_json(out/'progress.json',dict(phase='predicting',fit_seconds=time.monotonic()-tic))
        prediction=np.empty(last-first,dtype='float32')
        for a in range(first,last,100000):
            values=c['x']['rank'][a:min(last,a+100000)][:,cols]
            prediction[a-first:a-first+len(values)]=model.predict(values)
    assert np.isfinite(prediction).all()
    np.save(out/'prediction.npy',prediction);joblib.dump(model,out/'model.joblib')
    pd.DataFrame(dict(factor=[c['names'][i] for i in cols],importance=model.feature_importances_)).to_csv(out/'feature_importance.csv',index=False)
    daily=[]
    for sl in c['slices']:
        if sl.start<first or sl.stop>last: continue
        a=prediction[sl.start-first:sl.stop-first];y=c['y'][label][sl,0];valid=np.isfinite(y)
        ic=float(np.corrcoef(rankdata(a[valid]),rankdata(y[valid]))[0,1]) if valid.sum()>=30 and np.ptp(a[valid]) else np.nan
        liquid=valid&np.isfinite(liquidity[sl])&(liquidity[sl]>=5e7)
        liq_ic=float(np.corrcoef(rankdata(a[liquid]),rankdata(y[liquid]))[0,1]) if liquid.sum()>=30 and np.ptp(a[liquid]) else np.nan
        daily.append(dict(trade_date=str(c['dates'][sl.start])[:10],rank_ic=ic,liquid_rank_ic=liq_ic,rows=int(valid.sum())))
    pd.DataFrame(daily).to_csv(out/'daily_ic.csv',index=False)
    result=dict(label=label,model=model_name,pool=pool,recipe=recipe,cut=cut,train_rows=len(idx),test_rows=len(prediction),
        rank_ic=float(pd.DataFrame(daily).rank_ic.mean()),liquid_rank_ic=float(pd.DataFrame(daily).liquid_rank_ic.mean()),seconds=time.monotonic()-tic,
        last_training_signal=str(c['dates'][idx].max()),last_known=str(c['known'][idx].max()))
    write_json(out/'receipt.json',dict(task=task,result=result,first=int(first),last=int(last),
        parameters=model.get_params(),columns=[c['names'][i] for i in cols],
        plan_sha256=digest(BASE/'fit_plan.json'),source_sha256=digest(__file__),holdout_accessed=False,
        files={f.name:digest(f) for f in out.iterdir() if f.is_file() and f.name not in {'receipt.json','progress.json'}}))
    write_json(out/'progress.json',dict(phase='complete',seconds=result['seconds']))
    print('Completed fit',task_name(task),round(result['seconds'],1),'seconds',flush=True)
    return result


def main():
    global CFG
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=10);args=ap.parse_args()
    CFG=yaml.safe_load(CONFIG.read_text());require_sealed_research_policy(CFG)
    c=context();assert_research_dates(c['dates']);prepare_liquidity(c)
    tasks=[(label,model,pool,recipe,f'{cut}-01-01') for label in CFG['labels'] for cut in CFG['folds'] for pool,recipe in CFG['new_fit_recipes'] for model in CFG['models']]
    assert len(tasks)==60
    implementations={n:digest(ROOT/n) for n in ['scripts/fit_forest_objective_v73.py','src/quant_research/finance_subset.py','src/quant_research/forest_objective.py',
        'config/forest_objective_v73.yaml','scripts/research_end_to_end_v51.py']}
    inputs={str((PARENT/'inputs'/n).relative_to(ROOT)):digest(PARENT/'inputs'/n)
        for n in ['keys.parquet','manifest.json','rank.npy','close5d.npy','open5d.npy']}
    inputs[str((BASE/'liquidity.npy').relative_to(ROOT))]=digest(BASE/'liquidity.npy')
    inputs[str((BASE/'liquidity_lineage.json').relative_to(ROOT))]=digest(BASE/'liquidity_lineage.json')
    freeze_plan(BASE/'fit_plan.json',dict(tasks=tasks,implementation=implementations,inputs=inputs,
        parent_data_release_sha256=digest(PARENT/'data_release.json'),holdout_accessed=False,
        feature_count=61,new_fit_recipes=CFG['new_fit_recipes'],search_enabled=False))
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(fit_one,t):t for t in tasks}
        for future in as_completed(futures):
            task=futures[future]
            try: row=dict(task=task,status='COMPLETE',result=future.result())
            except Exception as e: row=dict(task=task,status='FAILED_RETAINED',error=repr(e),traceback=traceback.format_exc())
            results.append(row);write_json(BASE/'fit_status.json',dict(planned=60,finished=len(results),results=results))
    if any(r['status']!='COMPLETE' for r in results): raise RuntimeError('Review every retained fit failure')
    for name,sha in implementations.items(): assert digest(ROOT/name)==sha,name
    print('All sixty research fits complete; no 2025/2026 access',flush=True)


if __name__=='__main__': main()
