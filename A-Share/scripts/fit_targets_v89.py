"""Two fixed alternative Y transforms; identical pre-2025 CatBoost/X/weights.

Transforms were already prepared causally in V81. The observed development
period is never passed to fit, early stopping, target scaling or weights.
"""
import json,multiprocessing,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,joblib,yaml
from catboost import CatBoostRegressor
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.model_audit_v76 import training_rows,equal_date_weights
from quant_research.local_cache_v82 import local_copy
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_development_v89';P=ROOT/'data/processed/a_share_research_v81';F=ROOT/'data/processed/a_share_research_v82'
S=ROOT/'data/processed/a_share_final_evaluation_v88';C={}


def one(task):
    label,target=task;folder=B/f'fits/{label}__{target}';folder.mkdir(parents=True,exist_ok=True)
    require(not (folder/'receipt.json').exists(),'Model already fit; do not silently refit')
    y=C[label];ix=training_rows(C['dates'],C['known'],y[:,0],'2010-01-01','2025-01-01');column={'z':2,'rank':3}[target]
    require(C['dates'].max()<np.datetime64('2025-01-01') and C['known'][ix].max()<np.datetime64('2025-01-01'),'Training scope violation')
    params=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text())['model_parameters'];model=CatBoostRegressor(**params);start=time.monotonic()
    model.fit(np.asarray(C['x'][ix],np.float32),y[ix,column],sample_weight=equal_date_weights(C['dates'][ix]))
    joblib.dump(model,folder/'model.joblib');pred=np.empty(len(C['future']),dtype='float32')
    for j in range(0,len(pred),100000):pred[j:j+100000]=model.predict(C['future'][j:j+100000])
    require(np.isfinite(pred).all(),'Invalid transformed-target forecast');np.save(folder/'prediction.npy',pred)
    smoke=ix[::max(1,len(ix)//2000)];np.savez(folder/'training_smoke.npz',indices=smoke,predictions=model.predict(C['x'][smoke]))
    record=dict(label=label,target=target,target_column=column,parameters=params,train_rows=len(ix),
        last_label_known=str(C['known'][ix].max()),last_signal=str(C['dates'][ix].max()),
        train_start='2010-01-01',cutoff_exclusive='2025-01-01',input_factors=279,x='rank',equal_date_weights=True,
        post2025_labels_used=False,post2025_early_stopping=False,seconds=time.monotonic()-start,
        plan_sha256=sha256(B/'target_fit_plan.json'),source_sha256=sha256(__file__),
        files={p.name:sha256(p) for p in folder.iterdir() if p.name!='receipt.json'})
    freeze_plan(folder/'receipt.json',record);print('FIT COMPLETE',label,target,record['seconds'],flush=True);return record


def main():
    files=[P/'inputs/keys.parquet',P/'inputs/close5d.npy',P/'inputs/open5d.npy',F/'inputs/rank.npy',S/'inputs/rank.npy',
        S/'inputs/keys.parquet',ROOT/'config/final_evaluation_v88.yaml',ROOT/'config/development_v89.yaml',Path(__file__)]
    jobs=[(label,target) for label in ['close5d','open5d'] for target in ['z','rank']]
    freeze_plan(B/'target_fit_plan.json',dict(tasks=jobs,inputs={str(p.relative_to(ROOT)):sha256(p) for p in files},
        models=4,only_difference='preexisting Y=z or Y=rank instead of Y=median; same CatBoost settings and X',
        evaluation_classification='observed_development',post2025_label_fit=False,early_stopping=False,all_trials_retained=True))
    keys=pd.read_parquet(P/'inputs/keys.parquet');C.update(dates=keys.trade_date.to_numpy('datetime64[ns]'),known=keys.known5.to_numpy('datetime64[ns]'))
    C['x']=np.load(local_copy(F/'inputs/rank.npy',sha256(F/'inputs/rank.npy')),mmap_mode='r');C['future']=np.load(S/'inputs/rank.npy',mmap_mode='r')
    for label in ['close5d','open5d']:C[label]=np.load(P/f'inputs/{label}.npy',mmap_mode='r')
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
        rows=[f.result() for f in as_completed([pool.submit(one,j) for j in jobs])]
    save(B/'target_fit_acceptance.json',dict(status='PASS',models=rows,post2025_labels_used=False))


if __name__=='__main__':main()
