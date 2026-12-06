"""One frozen forecast per model; no heldout labels enter the predictor."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
import joblib,numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.close1d_baselines import daily_slices
P=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/final_holdout_v66.yaml'


def one(task):
    label,name=task;out=P/'final_evaluation/predictions';out.mkdir(exist_ok=True);dest=out/f'{label}__{name}.npy';receipt=dest.with_suffix('.json')
    source=P/'fits'/f'{label}__{name}'/'receipt.json';r=json.loads(source.read_text())
    assert r['last_label_known']<'2025-01-01' and not r['holdout_labels_used'] and not r['holdout_observations_used']
    assert digest(source.parent/'model.joblib')==r['model_sha256']
    if receipt.exists():
        a=json.loads(receipt.read_text());assert a['sha256']==digest(dest) and a['model_receipt_sha256']==digest(source);return a
    x=np.load(P/'final_evaluation/inputs/rank.npy',mmap_mode='r');model=joblib.load(source.parent/'model.joblib')
    pred=model.predict(x).astype('float32');assert np.isfinite(pred).all();np.save(dest,pred)
    a=dict(label=label,model=name,rows=len(pred),sha256=digest(dest),model_receipt_sha256=digest(source),
        input_manifest_sha256=digest(P/'final_evaluation/inputs/manifest.json'),source_sha256=digest(__file__),heldout_labels_used=False)
    freeze_plan(receipt,a);print('Fixed forecast',label,name,len(pred),flush=True);return a


def main():
    a=argparse.ArgumentParser();a.add_argument('--ready-only',action='store_true');args=a.parse_args()
    jobs=[(label,name) for label in ['close5d','open5d'] for name in ['rf','extratrees']]
    if args.ready_only:jobs=[t for t in jobs if (P/'fits'/f'{t[0]}__{t[1]}'/'receipt.json').exists()]
    else:assert json.loads((P/'fit_acceptance.json').read_text())['models_fitted']==4
    with ProcessPoolExecutor(max_workers=min(4,len(jobs))) as pool:rows=list(pool.map(one,jobs))
    if args.ready_only:return
    out=P/'final_evaluation/predictions';k=pd.read_parquet(P/'final_evaluation/inputs/keys.parquet');slices=list(daily_slices(k.trade_date.to_numpy()));files={}
    for label in ['close5d','open5d']:
        predictions=[np.load(out/f'{label}__{name}.npy',mmap_mode='r') for name in ['rf','extratrees']]
        ensemble=np.zeros(len(k),dtype='float64')
        for sl in slices:ensemble[sl]=np.mean([2*(rankdata(a[sl])-1)/max(1,sl.stop-sl.start-1)-1 for a in predictions],axis=0)
        np.save(out/f'{label}__forest_rank.npy',ensemble)
        for name in ['rf','extratrees','forest_rank']:files[f'{label}__{name}.npy']=digest(out/f'{label}__{name}.npy')
    freeze_plan(out/'manifest.json',dict(files=files,protocol_sha256=digest(CONFIG),fit_acceptance_sha256=digest(P/'fit_acceptance.json'),
        inputs_sha256=digest(P/'final_evaluation/inputs/manifest.json'),source_sha256=digest(__file__),holdout_accessed=True,
        heldout_labels_used=False,weights_updated_during_holdout=False,ensemble_dtype='float64_like_frozen_parent'))
    print('All final frozen forecasts accepted',len(k),flush=True)


if __name__=='__main__':main()
