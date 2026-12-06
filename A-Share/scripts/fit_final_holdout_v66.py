"""Fit the four predeclared RF/ET models once on Data60 matured rows only."""
import os
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.multifold_protocol import matured_mask
from quant_research.holdout_authorization import evaluation_scope
from research_end_to_end_v51 import context,tree_model
from fit_rich_factor_study import write_json

P=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/final_holdout_v66.yaml'


def one(label,name):
    folder=P/'fits'/f'{label}__{name}';folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'receipt.json'
    if receipt.exists():
        r=json.loads(receipt.read_text());assert r['model_sha256']==digest(folder/'model.joblib')
        assert r['protocol_sha256']==digest(CONFIG);return r
    c=context();y=c['y'][label]
    mask=matured_mask(c['dates'],c['known'],y[:,0],'2025-01-01')&(c['dates']>=np.datetime64('2010-01-01'))
    ix=np.flatnonzero(mask);assert len(ix)>0 and c['known'][ix].max()<np.datetime64('2025-01-01')
    x=np.asarray(c['x']['rank'][ix],dtype=np.float32);target=y[ix,1]
    _,counts=np.unique(c['dates'][ix],return_counts=True)
    w=np.repeat(len(ix)/(len(counts)*counts),counts)
    model=tree_model(name);params=model.get_params();assert params['n_estimators']==128 and params['max_samples']==.1
    started=time.monotonic()
    with threadpool_limits(limits=4):model.fit(x,target,sample_weight=w)
    joblib.dump(model,folder/'model.joblib')
    sample=ix[::max(1,len(ix)//2000)];pred=model.predict(c['x']['rank'][sample]);assert np.isfinite(pred).all()
    np.savez(folder/'training_smoke.npz',indices=sample,predictions=pred)
    r=dict(model=name,label=label,training_start_inclusive='2010-01-01',training_cutoff_exclusive='2025-01-01',
        training_rows=len(ix),last_signal=str(c['dates'][ix].max()),last_label_known=str(c['known'][ix].max()),
        input_sha256=digest(ROOT/'data/processed/a_share_end_to_end_v60/inputs/manifest.json'),parameters=params,
        x='rank',y='median',equal_date_weights=True,protocol_sha256=digest(CONFIG),
        source_sha256=digest(__file__),model_factory_sha256=digest(ROOT/'scripts/research_end_to_end_v51.py'),
        model_sha256=digest(folder/'model.joblib'),smoke_sha256=digest(folder/'training_smoke.npz'),
        seconds=time.monotonic()-started,holdout_labels_used=False,holdout_observations_used=False)
    freeze_plan(receipt,r);print('Fitted final frozen model',label,name,r['training_rows'],round(r['seconds'],1),flush=True);return r


def main():
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25')
    c=context();assert c['dates'].max()<np.datetime64('2025-01-01')
    jobs=[(label,name) for label in ('close5d','open5d') for name in ('rf','extratrees')]
    freeze_plan(P/'fit_plan.json',dict(jobs=jobs,protocol_sha256=digest(CONFIG),source_sha256=digest(__file__),
        parent_data_release_sha256=digest(ROOT/'data/processed/a_share_end_to_end_v60/data_release.json'),
        cutoff_exclusive='2025-01-01',fit_test_labels=False,retune=False))
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(one,*t) for t in jobs]
        for f in as_completed(futures):rows.append(f.result())
    freeze_plan(P/'fit_acceptance.json',dict(models=rows,models_fitted=4,all_last_known_before_2025=True,
        source_sha256=digest(__file__),holdout_labels_used=False,retune=False))


if __name__=='__main__':main()
