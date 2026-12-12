"""Two locked CatBoost fits; no reserved observations or labels are read here."""
import json,multiprocessing,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import joblib,numpy as np,pandas as pd,yaml
from catboost import CatBoostRegressor
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.holdout_authorization import evaluation_scope
from quant_research.model_audit_v76 import training_rows,equal_date_weights
from quant_research.local_cache_v82 import local_copy
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'
CONFIG=ROOT/'config/final_evaluation_v88.yaml'
C={}


def one(label):
    cfg=yaml.safe_load(CONFIG.read_text());dest=B/'fits'/label;dest.mkdir(parents=True,exist_ok=True)
    y=C['y'][label];ix=training_rows(C['dates'],C['known'],y[:,0],'2010-01-01','2025-01-01')
    require(len(ix)>0 and C['known'][ix].max()<np.datetime64('2025-01-01'),'Immature training label')
    require(C['dates'].max()<np.datetime64('2025-01-01'),'Fit accessed reserved rows')
    params=cfg['model_parameters'];model=CatBoostRegressor(**params);started=time.monotonic()
    model.fit(np.asarray(C['x'][ix],np.float32),y[ix,1],sample_weight=equal_date_weights(C['dates'][ix]))
    joblib.dump(model,dest/'model.joblib');sample=ix[::max(1,len(ix)//2000)]
    pred=model.predict(C['x'][sample]);require(np.isfinite(pred).all(),'Invalid model smoke')
    np.savez(dest/'training_smoke.npz',indices=sample,predictions=pred)
    receipt=dict(label=label,parameters=params,training_start='2010-01-01',training_cutoff_exclusive='2025-01-01',
        last_signal=str(C['dates'][ix].max()),last_label_known=str(C['known'][ix].max()),train_rows=len(ix),
        factors=279,equal_date_weights=True,target='median',holdout_labels_used=False,holdout_observations_used=False,
        protocol_sha256=sha256(CONFIG),source_sha256=sha256(__file__),fit_plan_sha256=sha256(B/'fit_plan.json'),
        seconds=time.monotonic()-started,files={p.name:sha256(p) for p in dest.iterdir() if p.name!='receipt.json'})
    freeze_plan(dest/'receipt.json',receipt);print('Frozen fit completed',label,len(ix),round(receipt['seconds'],1),flush=True)
    return receipt


def main():
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25')
    parent=ROOT/'data/processed/a_share_research_v87/delivery_release.json';cfg=yaml.safe_load(CONFIG.read_text())
    require(sha256(parent)==cfg['parent_sha256'],'Parent changed');files=json.loads(parent.read_text())['files']
    names=['data/processed/a_share_research_v82/inputs/rank.npy','data/processed/a_share_research_v81/inputs/keys.parquet',
        'data/processed/a_share_research_v81/inputs/close5d.npy','data/processed/a_share_research_v81/inputs/open5d.npy',
        'data/processed/a_share_research_v82/inputs/manifest.json']
    inputs={n:files[n] for n in names};freeze_plan(B/'fit_plan.json',dict(source_sha256=sha256(__file__),
        protocol_sha256=sha256(CONFIG),preregistration_sha256=sha256(B/'preregistration.json'),inputs=inputs,labels=['close5d','open5d'],
        refit=False,model_selection_enabled=False,holdout_labels_used=False))
    verify_files(ROOT,inputs)
    keys=pd.read_parquet(ROOT/names[1]);dates=keys.trade_date.to_numpy('datetime64[ns]')
    C.update(dates=dates,known=keys.known5.to_numpy('datetime64[ns]'),
        x=np.load(local_copy(ROOT/names[0],inputs[names[0]]),mmap_mode='r'),
        y={l:np.load(ROOT/f'data/processed/a_share_research_v81/inputs/{l}.npy',mmap_mode='r') for l in ['close5d','open5d']})
    require(C['x'].shape==(len(keys),279),'Wrong factor matrix')
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('fork')) as pool:
        rows=[f.result() for f in as_completed([pool.submit(one,l) for l in ['close5d','open5d']])]
    save(B/'fit_acceptance.json',dict(status='PASS',models=rows,models_fitted=2,holdout_labels_used=False,
        source_sha256=sha256(__file__),protocol_sha256=sha256(CONFIG)))


if __name__=='__main__':main()
