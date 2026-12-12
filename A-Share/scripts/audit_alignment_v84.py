"""Independently reconstruct training populations, losses and every saved prediction."""
import argparse,json,hashlib,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
import joblib,numpy as np,pandas as pd
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from train_alignment_v84 import B,DATA,ROOT,context,task_id,save


def digest_array(x):
    a=np.ascontiguousarray(x);h=hashlib.sha256(str((a.dtype.str,a.shape)).encode());h.update(a.view('u1'));return h.hexdigest()


def preparation():
    c=context();known=np.asarray(c['liquidity']);checks=0
    for year in range(2010,2025):
        f=pd.read_parquet(DATA/f'daily/year={year}/data.parquet',columns=['security_id','trade_date','amount_mean_20d','volatility_20d'])
        ix=np.flatnonzero(c['keys'].trade_date.dt.year.eq(year))
        index=pd.MultiIndex.from_frame(c['keys'].iloc[ix][['security_id','trade_date']])
        ref=f.set_index(['security_id','trade_date']).reindex(index)[['amount_mean_20d','volatility_20d']].to_numpy(float)
        require(np.array_equal(ref,known[ix],equal_nan=True),'Unimputed native factor alignment differs');checks+=len(ix)
    adv,sigma=known.T;valid=np.isfinite(adv)&(adv>=50000000)&np.isfinite(sigma)&(sigma>0)
    require(np.array_equal(valid,c['liquid']),'Unknown/native liquidity eligibility differs')
    cost=np.full(len(adv),np.nan);cost[valid]=np.minimum(.15,np.maximum(.005,sigma[valid]))*np.sqrt(500000/adv[valid])
    for s in c['slices']:
        ok=valid[s]
        if ok.any():cost[s][ok]-=np.quantile(cost[s][ok],.5)
    require(np.allclose(cost,c['cost'],atol=0,rtol=1e-14,equal_nan=True),'Independent impact proxy/centering differs')
    save(B/'preparation_audit_acceptance.json',dict(status='PASS',rows=checks,eligible=int(valid.sum()),source_sha256=sha256(__file__)))


def one(t):
    c=context();folder=B/'fits'/task_id(t);r=json.loads((folder/'receipt.json').read_text());verify_files(folder,r['files'],workers=1)
    require(r['task']==t and r['source_sha256']==sha256(ROOT/'scripts/train_alignment_v84.py') and r['plan_sha256']==sha256(B/'plan.json'),'Fit provenance changed')
    require(r['preparation_sha256']==sha256(B/'preparation_acceptance.json'),'Preparation changed after fitting')
    adv,sigma=np.asarray(c['liquidity']).T
    valid=np.isfinite(adv)&(adv>=50000000)&np.isfinite(sigma)&(sigma>0)
    raw=c['y'][t['label']][:,0]
    mask=(c['dates']>=np.datetime64('2010-01-01'))&(c['dates']<np.datetime64(t['cut']))&~np.isnat(c['known'])&(c['known']<np.datetime64(t['cut']))&np.isfinite(raw)&valid
    ix=np.where(mask)[0];savedix=np.load(folder/'training_indices.npy')
    require(np.array_equal(ix,savedix) and len(ix)==r['train_rows'] and str(c['known'][ix].max())==r['last_known'],'Training population/maturity differs')
    y=np.asarray(c['y'][t['label']][ix,1],float)
    if t['variant']=='liquid_cost':y=y-np.asarray(c['cost'][ix])
    y=y.astype('float32')
    dates=c['dates'][ix];counts=pd.Series(dates).value_counts();w=len(ix)/(len(counts)*pd.Series(dates).map(counts).to_numpy())
    require(digest_array(y)==r['target_sha256'] and digest_array(w)==r['weights_sha256'],'Actual training target/weights differ')
    model=joblib.load(folder/'model.joblib');params=model.get_params();require(params==r['parameters'] and model.tree_count_==240,'Frozen CatBoost parameters differ')
    expected_loss='Huber:delta=0.05' if t['variant']=='liquid_huber' else 'RMSE'
    require(params['loss_function']==expected_loss and params['random_seed']==42 and params['depth']==6,'Unexpected loss/seed/size')
    prediction=np.load(folder/'prediction.npy',mmap_mode='r');first=r['first'];last=r['last']
    require(first==np.searchsorted(c['dates'],np.datetime64(t['cut'])) and last==len(c['dates']) and len(prediction)==last-first,'Full prediction pool was trimmed')
    max_error=0.;checked=0;loss=0.;weight=0.
    for start in range(first,last,100000):
        end=min(start+100000,last);p=model.predict(c['rank'][start:end],thread_count=2).astype('float32')
        error=float(np.max(abs(p-prediction[start-first:end-first])));require(error==0,'Saved predictions differ');max_error=max(max_error,error);checked+=len(p)
    for start in range(0,len(ix),100000):
        end=min(start+100000,len(ix));p=model.predict(c['rank'][ix[start:end]],thread_count=2);d=np.abs(p-y[start:end]);ww=w[start:end]
        term=np.where(d<=.05,.5*d*d,.05*(d-.025)) if t['variant']=='liquid_huber' else d*d
        loss+=float(ww@term);weight+=float(ww.sum())
    loss=loss/weight if t['variant']=='liquid_huber' else np.sqrt(loss/weight)
    curve=r['last_train_metric'];require(len(curve)==1,'Unexpected metric schema');name=next(iter(curve));reported=curve[name][-1]
    require(len(curve[name])==240 and abs(loss-reported)<=max(1e-9,abs(reported)*2e-6),'Independent final training objective differs')
    result=dict(status='PASS',task=t,checked_predictions=checked,prediction_max_error=max_error,
        independent_training_loss=float(loss),reported_training_loss=float(reported),loss_error=float(abs(loss-reported)),
        receipt_sha256=sha256(folder/'receipt.json'),train_rows=len(ix),source_sha256=sha256(__file__))
    save(B/'model_audit'/(task_id(t)+'.json'),result);print('Audited fit',task_id(t),flush=True);return result


def main(workers=15):
    freeze_plan(B/'model_audit_plan.json',dict(source_sha256=sha256(__file__),plan_sha256=sha256(B/'plan.json'),
        scope='Every native liquidity row, every training index/target/weight identity, full training objective, every float32 forecast; no heldout outcomes.',holdout_accessed=False))
    require(json.loads((B/'fit_acceptance.json').read_text())['status']=='PASS','Fits incomplete');context();preparation()
    rows=[];tasks=json.loads((B/'plan.json').read_text())['tasks']
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,t) for t in tasks]):rows.append(f.result());save(B/'model_audit_progress.json',dict(completed=len(rows),planned=30))
    save(B/'model_audit_acceptance.json',dict(status='PASS',checked=30,results=rows,source_sha256=sha256(__file__),holdout_accessed=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=15);main(p.parse_args().workers)
