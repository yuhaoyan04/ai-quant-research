"""Independent row-boundary, feature, serialized-model and prediction checks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import joblib,numpy as np,pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan,verify_cached_bundle
from research_end_to_end_v51 import context,P as PARENT,tree_model
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_finance_dependence_v71'


def one(task):
    label,name,cut=task;c=context()
    cfg=yaml.safe_load((ROOT/'config/finance_dependence_v71.yaml').read_text())
    folder=BASE/'fits'/'__'.join(task)
    r=json.loads((folder/'receipt.json').read_text());verify_cached_bundle(folder,r)
    assert not r['holdout_accessed'] and r['plan_sha256']==digest(BASE/'fit_plan.json')
    assert r['source_sha256']==digest(ROOT/'scripts/fit_finance_subset_v71.py')
    # Independently express sample eligibility using the saved key table.
    keys=c['keys'];known=pd.to_datetime(keys.known5);dates=pd.to_datetime(keys.trade_date)
    valid=(dates>=pd.Timestamp('2010-01-01'))&(dates<pd.Timestamp(cut))&(known<pd.Timestamp(cut))&np.isfinite(c['y'][label][:,0])
    indices=np.flatnonzero(valid.to_numpy())
    assert len(indices)==r['result']['train_rows']
    assert str(c['known'][indices].max())==r['result']['last_known'] and r['result']['last_known']<cut
    assert str(c['dates'][indices].max())==r['result']['last_training_signal']
    columns=[n for n in c['names'] if n not in cfg['removed_columns']]
    assert r['columns']==columns and len(columns)==53
    model=joblib.load(folder/'model.joblib')
    expected=tree_model(name).get_params();actual=model.get_params()
    assert {k:v for k,v in actual.items() if k!='n_jobs'}=={k:v for k,v in expected.items() if k!='n_jobs'}
    assert model.n_features_in_==53 and len(model.estimators_)==128
    first,last=r['first'],r['last']
    assert first==int(np.searchsorted(c['dates'],np.datetime64(cut)))
    assert last==int(np.searchsorted(c['dates'],np.datetime64('2025-01-01')))
    pred=np.load(folder/'prediction.npy',mmap_mode='r')
    assert pred.shape==(last-first,) and np.isfinite(pred).all()
    sample=np.unique(np.r_[np.arange(first,min(first+100,last)),np.arange(max(first,last-100),last),
                            np.random.default_rng(42).integers(first,last,size=200)])
    cols=[c['names'].index(n) for n in columns]
    model.n_jobs=1
    check=model.predict(c['x']['rank'][sample][:,cols])
    np.testing.assert_allclose(check,pred[sample-first],atol=1e-8,rtol=1e-6)
    return dict(task=task,receipt_sha256=digest(folder/'receipt.json'),files=r['files'],
        train_index_sha256=hashlib.sha256(indices.astype('int64').tobytes()).hexdigest(),
        training_rows=len(indices),prediction_rows=len(pred),sampled_predictions=len(sample),
        max_sampled_prediction_error=float(np.max(abs(check-pred[sample-first]))),feature_count=53,
        last_known=r['result']['last_known'],cut=cut)


def main():
    plan=json.loads((BASE/'fit_plan.json').read_text());status=json.loads((BASE/'fit_status.json').read_text())
    assert status['finished']==20 and all(r['status']=='COMPLETE' for r in status['results'])
    for name,sha in plan['implementation'].items(): assert digest(ROOT/name)==sha,name
    for name,sha in plan['inputs'].items(): assert digest(ROOT/name)==sha,name
    context()
    with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(one,plan['tasks']))
    freeze_plan(BASE/'fit_acceptance.json',dict(status='ALL_20_RESEARCH_FITS_AUDITED',fits=20,results=results,
        source_sha256=digest(__file__),plan_sha256=digest(BASE/'fit_plan.json'),holdout_accessed=False,
        date_boundaries_recomputed=True,feature_columns_checked=True,serialized_models_checked=True))
    print('20 research fits independently audited; every known date precedes cutoff; 53 inputs checked',flush=True)


if __name__=='__main__': main()
