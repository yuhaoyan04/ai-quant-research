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

BASE=ROOT/'data/processed/a_share_forest_objective_v73'


def one(task):
    label,name,pool,recipe,cut=task;c=context()
    cfg=yaml.safe_load((ROOT/'config/forest_objective_v73.yaml').read_text())
    folder=BASE/'fits'/'__'.join(task)
    r=json.loads((folder/'receipt.json').read_text());verify_cached_bundle(folder,r)
    assert not r['holdout_accessed'] and r['plan_sha256']==digest(BASE/'fit_plan.json')
    assert r['source_sha256']==digest(ROOT/'scripts/fit_forest_objective_v73.py')
    # Independently express sample eligibility using the saved key table.
    keys=c['keys'];known=pd.to_datetime(keys.known5);dates=pd.to_datetime(keys.trade_date)
    valid=(dates>=pd.Timestamp('2010-01-01'))&(dates<pd.Timestamp(cut))&(known<pd.Timestamp(cut))&np.isfinite(c['y'][label][:,0])
    if pool=='liquid':
        liquidity=np.load(BASE/'liquidity.npy',mmap_mode='r')
        valid=valid&np.isfinite(liquidity)&(liquidity>=5e7)
    indices=np.flatnonzero(valid.to_numpy())
    assert len(indices)==r['result']['train_rows']
    assert str(c['known'][indices].max())==r['result']['last_known'] and r['result']['last_known']<cut
    assert str(c['dates'][indices].max())==r['result']['last_training_signal']
    columns=list(c['names'])
    assert r['columns']==columns and len(columns)==61
    model=joblib.load(folder/'model.joblib')
    expected=tree_model(name).get_params();actual=model.get_params()
    assert {k:v for k,v in actual.items() if k!='n_jobs'}=={k:v for k,v in expected.items() if k!='n_jobs'}
    assert model.n_features_in_==61 and len(model.estimators_)==128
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
        max_sampled_prediction_error=float(np.max(abs(check-pred[sample-first]))),feature_count=61,
        last_known=r['result']['last_known'],cut=cut,pool=pool,recipe=recipe)



def audit_liquidity_and_targets():
    c=context();amount=np.load(BASE/'liquidity.npy',mmap_mode='r')
    lineage=json.loads((BASE/'liquidity_lineage.json').read_text())
    assert not lineage['imputation'] and not lineage['holdout_accessed']
    assert digest(BASE/'liquidity.npy')==lineage['array_sha256']
    assert digest(PARENT/'inputs/keys.parquet')==lineage['keys_sha256']
    checks=[]
    for source,sha in lineage['sources'].items():
        assert digest(ROOT/source)==sha,source
        year=int(source.split('year=')[1][:4])
        available=np.flatnonzero((c['dates']>=np.datetime64(f'{year}-01-01'))&(c['dates']<np.datetime64(f'{year+1}-01-01')))
        sample=np.random.default_rng(year).choice(available,size=min(30,len(available)),replace=False)
        frame=pd.read_parquet(ROOT/source,columns=['security_id','trade_date','amount_mean_20d'])
        frame.trade_date=pd.to_datetime(frame.trade_date);lookup=frame.set_index(['security_id','trade_date']).amount_mean_20d
        for i in sample:
            row=c['keys'].iloc[i];expected=lookup.loc[row.security_id,pd.Timestamp(row.trade_date)]
            assert (pd.isna(expected) and np.isnan(amount[i])) or expected==amount[i]
        checks.append(dict(year=year,rows=len(sample)))
    # Stored raw returns are float32, so full-precision ties can collapse at
    # that interface. Distinct float32 return groups must keep rank order.
    for label in ['close5d','open5d']:
        candidates=[sl for sl in c['slices'] if c['dates'][sl.stop-1]<np.datetime64('2024-01-01')]
        indices=np.linspace(0,len(candidates)-1,30,dtype=int)
        for i in indices:
            sl=candidates[i];raw=c['y'][label][sl,0];rank=c['y'][label][sl,3];valid=np.isfinite(raw)
            assert np.array_equal(valid,np.isfinite(rank))
            a,b=raw[valid],rank[valid]
            if len(a)<2:continue
            assert b.min()>=-1 and b.max()<=1 and abs(float(b.mean()))<1e-6
            order=np.argsort(a,kind='stable');a,b=a[order],b[order]
            starts=np.r_[0,np.flatnonzero(np.diff(a)>0)+1];ends=np.r_[starts[1:],len(a)]
            last=-np.inf
            for start,end in zip(starts,ends):
                low=2*start/(len(a)-1)-1;high=2*(end-1)/(len(a)-1)-1
                assert b[start:end].min()>=low-2e-7 and b[start:end].max()<=high+2e-7
                assert b[start:end].min()>=last-2e-7;last=b[start:end].max()
    freeze_plan(BASE/'liquidity_target_acceptance.json',dict(raw_liquidity_samples=checks,
        rank_days_per_label=30,float32_tie_groups_accounted=True,liquidity_imputed=False,
        source_sha256=digest(__file__),holdout_accessed=False))

def main():
    plan=json.loads((BASE/'fit_plan.json').read_text());status=json.loads((BASE/'fit_status.json').read_text())
    assert status['finished']==60 and all(r['status']=='COMPLETE' for r in status['results'])
    for name,sha in plan['implementation'].items(): assert digest(ROOT/name)==sha,name
    for name,sha in plan['inputs'].items(): assert digest(ROOT/name)==sha,name
    audit_liquidity_and_targets()
    with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(one,plan['tasks']))
    freeze_plan(BASE/'fit_acceptance.json',dict(status='ALL_60_RESEARCH_FITS_AUDITED',fits=60,results=results,
        source_sha256=digest(__file__),plan_sha256=digest(BASE/'fit_plan.json'),holdout_accessed=False,
        date_boundaries_recomputed=True,feature_columns_checked=True,serialized_models_checked=True))
    print('60 research fits independently audited; cutoffs, raw liquidity and target ranks checked',flush=True)


if __name__=='__main__': main()
