"""Review all saved Data60 fits without fitting or evaluating portfolio returns."""
import argparse,hashlib,inspect,json,multiprocessing,os,platform,traceback
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
import joblib,numpy as np,pandas as pd,sklearn,yaml
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.model_audit_v76 import training_rows,equal_date_weights,daily_statistics,linear_certificate,replay_bootstrap,factor_weights,stored_feature_count

BASE=ROOT/'data/processed/a_share_model_integrity_v76'
P=ROOT/'data/processed/a_share_end_to_end_v60'
C={}


def save(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


def context():
    if C:return C
    k=pd.read_parquet(P/'inputs/keys.parquet',columns=['trade_date','known5','security_id'])
    d=k.trade_date.to_numpy().astype('datetime64[ns]');known=pd.to_datetime(k.known5).to_numpy(dtype='datetime64[ns]')
    require(len(d)==11448840 and np.all(d[1:]>=d[:-1]) and d.max()<np.datetime64('2025-01-01'),'Unsorted/wrong research keys')
    require(not k.duplicated(['trade_date','security_id']).any(),'Duplicate prediction identity')
    starts=np.r_[0,np.flatnonzero(d[1:]!=d[:-1])+1];stops=np.r_[starts[1:],len(d)]
    for a,b in zip(starts,stops):require(np.isnat(known[a:b]).all() if np.isnat(known[a]) else np.all(known[a:b]==known[a]),'Mixed maturity dates within day')
    C.update(dates=d,known=known,starts=starts,stops=stops,days=d[starts],dayknown=known[starts],
        names=json.loads((P/'inputs/manifest.json').read_text())['factor_columns'],
        x={x:np.load(P/f'inputs/{x}.npy',mmap_mode='r') for x in ['raw','rank','z']},
        y={y:np.load(P/f'inputs/{y}.npy',mmap_mode='r') for y in ['close5d','open5d']})
    return C


def audit_stat(task):
    xname,label=task;c=context()
    with np.load(P/f'statistics/{xname}_{label}.npz') as archive:old={k:archive[k] for k in archive.files}
    arrays={k:np.empty_like(v) for k,v in old.items()};errors={k:0. for k in ['gram','cross','ymean','ic']}
    with threadpool_limits(limits=1):
        for i,(a,b) in enumerate(zip(c['starts'],c['stops'])):
            g,xy,my,n,ic=daily_statistics(c['x'][xname][a:b],c['y'][label][a:b],ic=xname=='rank')
            for k,v in [('gram',g),('cross',xy),('ymean',my),('counts',n),('ic',ic)]:
                arrays[k][i]=v
                if k=='counts':require(n==old[k][i],f'Counts differ {task} day {i}');continue
                require(np.allclose(v,old[k][i],rtol=3e-10,atol=2e-8 if xname=='raw' else 2e-12,equal_nan=True),f'Statistics differ {task} {k} day {i}')
                valid=np.isfinite(v)&np.isfinite(old[k][i])
                if np.any(valid):errors[k]=max(errors[k],float(np.max(np.abs(np.asarray(v)[valid]-old[k][i][valid])/(1+np.abs(old[k][i][valid])))))
    dest=BASE/f'statistics/{xname}_{label}.npz';dest.parent.mkdir(exist_ok=True);np.savez(dest,**arrays)
    out=dict(status='PASS',x=xname,label=label,days=len(c['starts']),relative_scaled_errors=errors,source_statistics_sha256=sha256(P/f'statistics/{xname}_{label}.npz'),independent_statistics_sha256=sha256(dest))
    save(BASE/f'statistics/{xname}_{label}.json',out);print('Independent statistics PASS',xname,label,flush=True);return out


def expected_parameters(name):
    base=name.split('_')[0]
    if base in ['rf','extratrees']:
        depth=8 if name.endswith('shallow') else 16 if name.endswith('deep') else 12
        return dict(n_estimators=128,max_depth=depth,min_samples_leaf=256,max_features=.5,bootstrap=True,max_samples=.1,random_state=42,n_jobs=4)
    if base=='xgb':return dict(n_estimators=300,max_depth=3 if name.endswith('shallow') else 7 if name.endswith('deep') else 5,learning_rate=.035,min_child_weight=256,subsample=.75,colsample_bytree=.8,reg_lambda=100,tree_method='hist',max_bin=128,objective='reg:squarederror',random_state=42,n_jobs=4)
    if base=='gbdt':return dict(max_iter=240,max_leaf_nodes=31,max_depth=6,learning_rate=.04,min_samples_leaf=256,l2_regularization=1.,early_stopping=False,random_state=42)
    if base=='catboost':return dict(iterations=240,depth=6,learning_rate=.04,l2_leaf_reg=100,loss_function='RMSE',bootstrap_type='Bernoulli',subsample=.75,random_seed=42,thread_count=4,verbose=False,allow_writing_files=False)
    raise ValueError('Unknown model '+name)


def audit_fit(path):
    path=Path(path);dest=BASE/'fits'/path.parent.name
    try:
        c=context();r=json.loads(path.read_text());label,name,x,recipe,start,cut,end,group=r['task'];folder=path.parent
        require(start<cut<end<='2025-01-01' and not r['holdout_accessed'],'Fit research boundary violation')
        idx=training_rows(c['dates'],c['known'],c['y'][label][:,0],start,cut)
        require(len(idx)==r['result']['train_rows'] and len(idx)>0,'Incorrect training mask')
        require(str(c['known'][idx].max())==r['last_known'] and str(c['dates'][idx].max())==r['last_signal'],'Incorrect maturity receipt')
        first,last=np.searchsorted(c['dates'],np.array([cut,end],dtype='datetime64[ns]'))
        require((first,last)==(r['first'],r['last']),'Prediction key offset mismatch')
        require(r['inputs_manifest_sha256']==sha256(P/'inputs/manifest.json'),'Unbound fit input manifest')
        predpath=folder/'prediction.npy';require(sha256(predpath)==r['prediction_sha256'],'Prediction hash mismatch')
        pred=np.load(predpath,mmap_mode='r');require(pred.shape==(last-first,) and len(pred)==r['result']['test_rows'] and np.isfinite(pred).all(),'Missing/nonfinite prediction rows')
        points=np.unique(np.r_[np.linspace(first,last-1,min(129,last-first),dtype=int),np.random.default_rng(42).integers(first,last,size=min(129,last-first))])
        daymask=(c['days']>=np.datetime64(start))&(c['days']<np.datetime64(cut))&(c['dayknown']<np.datetime64(cut))
        yi=['raw','median','z','rank'].index(recipe);extra={};modelpath=folder/'model.joblib'
        with threadpool_limits(limits=1):
            if name in ['ols','ridge','lasso','elasticnet']:
                model=joblib.load(modelpath);stats=np.load(BASE/f'statistics/{x}_{label}.npz');selected=daymask&(stats['counts']>0)
                extra.update(linear_certificate(stats['gram'][selected].mean(0),stats['cross'][selected,:,yi].mean(0),model['coefficients'],name,raw=x=='raw'))
                coef=model['coefficients'];reproduced=c['x'][x][points]@coef[1:]+coef[0]
            elif name in ['rank_equal_direction','z_equal_direction','rank_ic','z_ic']:
                stats=np.load(BASE/f'statistics/rank_{label}.npz');ic,w=factor_weights(stats['ic'][daymask],'equal' in name)
                f=pd.read_csv(folder/'factor_weights.csv');require(f.factor.tolist()==c['names'],'Factor weight order mismatch')
                require(np.allclose(f.train_ic,ic,rtol=1e-10,atol=1e-13) and np.allclose(f.weight,w,rtol=1e-10,atol=1e-13),'Training-only IC weights mismatch')
                source='z' if name.startswith('z_') else 'rank';reproduced=c['x'][source][points]@w;modelpath=folder/'factor_weights.csv'
                extra['ic_is']='mean training daily Spearman, also for Z scoring'
            else:
                model=joblib.load(modelpath);params=model.get_params();expected=expected_parameters(name)
                for key,value in expected.items():require(params.get(key)==value and r['parameters'].get(key)==value,'Model parameter mismatch '+key)
                require(stored_feature_count(model,name)==61,'Incorrect model feature count')
                if name=='catboost':extra.update(native_feature_count=len(model.feature_names_),generic_deserialized_feature_count=int(model.n_features_in_))
                if name.split('_')[0] in ['rf','extratrees']:
                    weights=equal_date_weights(c['dates'][idx]);stored=model._sample_weight
                    require(np.allclose(weights,stored,rtol=2e-14,atol=0),'Stored forest date weights mismatch')
                    require(model._n_samples==len(idx) and model._n_samples_bootstrap==max(int(.1*weights.sum()),1),'Bootstrap draw count mismatch')
                    require(len(model.estimators_)==128,'Incorrect forest size')
                    for tree in model.estimators_:
                        require(tree.tree_.max_depth<=expected['max_depth'],'Forest depth exceeds cap')
                        leaves=tree.tree_.children_left==-1
                        require((tree.tree_.n_node_samples[leaves]>=256).all(),'Forest leaf size violation')
                        require(tree.tree_.weighted_n_node_samples[0]==model._n_samples_bootstrap,'Forest double weighting/root draw mismatch')
                    yy=c['y'][label][idx,yi];replays=[]
                    for ti in [0,63,127]:
                        tree=model.estimators_[ti];observed=replay_bootstrap(weights,yy,tree.random_state,model._n_samples_bootstrap)
                        require(observed['unique']==tree.tree_.n_node_samples[0],'Bootstrap unique draw mismatch')
                        require(abs(observed['mean']-tree.tree_.value[0,0,0])<2e-12,'Bootstrap target/root mean mismatch')
                        replays.append(dict(tree=ti,**observed))
                    extra.update(weights_checked=len(weights),bootstrap_replays=replays,bootstrap_draws=model._n_samples_bootstrap,weight_semantics='date_equal_sampling_in_expectation_then_draw_count_tree_loss')
                if hasattr(model,'n_jobs'):model.set_params(n_jobs=1)
                reproduced=model.predict(c['x'][x][points],thread_count=1) if name=='catboost' else model.predict(c['x'][x][points])
        require(np.allclose(np.asarray(reproduced,dtype='float32'),pred[points-first],rtol=1e-6,atol=1e-7),'Saved model/prediction row mismatch')
        # The previous independent acceptance pins serialized models, not just predictions.
        old=C['accepted'].loc[folder.name];require(sha256(modelpath)==old.model_or_weights_sha256,'Model differs from accepted Data60 fit')
        require(sha256(path)==old.receipt_sha256,'Fit receipt changed since Data60 acceptance')
        result=dict(status='PASS',id=folder.name,model=name,label=label,train_rows=len(idx),prediction_rows=len(pred),prediction_samples=len(points),last_signal=r['last_signal'],last_known=r['last_known'],cut=cut,
            receipt_sha256=sha256(path),model_path=str(modelpath.relative_to(ROOT)),model_sha256=sha256(modelpath),prediction_path=str(predpath.relative_to(ROOT)),prediction_sha256=r['prediction_sha256'],**extra)
        save(dest.with_suffix('.json'),result);return result
    except Exception as exc:
        result=dict(status='FAIL',id=path.parent.name,error=str(exc),traceback=traceback.format_exc());save(dest.with_suffix('.failure.json'),result);return result


def register():
    require(not (BASE/'delivery_release.json').exists(),'Model review sealed; use canonical verifier')
    BASE.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'config/model_integrity_v76.yaml').read_text())
    require(not any(cfg[k] for k in ['holdout_accessed','model_fitting_enabled','performance_evaluation_enabled','strategy_changes_enabled']),'Audit cannot enable fitting or outcome selection')
    from quant_research.research_boundary import require_sealed_research_policy
    require_sealed_research_policy(cfg)
    parent=ROOT/cfg['parent_delivery'];require(sha256(parent)=='74d27495667364303b2a05f56a8dd021b9893214e84d5ff1578e99dd9f37c763','Data75 delivery changed')
    files={};m=json.loads((P/'inputs/manifest.json').read_text())
    for name,sha in m['files'].items():files[str((P/'inputs'/name).relative_to(ROOT))]=sha
    files[str((P/'inputs/keys.parquet').relative_to(ROOT))]=m['keys_sha256']
    stats=json.loads((P/'statistics_release.json').read_text())
    for name,sha in stats['files'].items():files[str((P/name).relative_to(ROOT))]=sha
    for name,sha in stats['producer_sources'].items():files[name]=sha
    # Bind input bytes directly to the data audit's independent acceptance.
    parentfiles=json.loads(parent.read_text())['files']
    for name,sha in files.items():
        if '/inputs/' in name:require(parentfiles.get(name)==sha,'Model input outside accepted Data75 data graph')
    verify_files(ROOT,files)
    paths=sorted((P/'fits').glob('*/receipt.json'));require(len(paths)==cfg['expected_fits'],'Incomplete fit inventory')
    plan=json.loads((P/'plan.json').read_text());planned={r['id'] for r in plan['tasks']}
    depth={f'{label}__{model}__rank_median__2010-01-01_2020-01-01_2025-01-01__depth' for label in ['close5d','open5d'] for model in ['rf_shallow','rf_deep','xgb_shallow','xgb_deep']}
    require({p.parent.name for p in paths}==planned|depth and len(planned)==950,'Fit task inventory differs from fixed protocol')
    from sklearn.ensemble import _forest
    versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
        sklearn_weighted_bootstrap_source_sha256=hashlib.sha256(inspect.getsource(_forest._parallel_build_trees).encode()).hexdigest(),
        sklearn_sampler_source_sha256=hashlib.sha256(inspect.getsource(_forest._generate_sample_indices).encode()).hexdigest())
    require(sklearn.__version__=='1.9.1','Unreviewed forest library semantics')
    fingerprint=dict(config_sha256=sha256(ROOT/'config/model_integrity_v76.yaml'),source_sha256=sha256(__file__),helper_sha256=sha256(ROOT/'src/quant_research/model_audit_v76.py'),
        parent_sha256=sha256(parent),input_files=files,old_acceptance_sha256=sha256(ROOT/'data/processed/a_share_entitlements_v60/fit_acceptance.csv'),
        old_plan_sha256=sha256(P/'plan.json'),fit_receipts={str(p.relative_to(ROOT)):sha256(p) for p in paths},versions=versions,
        failure_policy='Keep every failed attempt; no outcome-based promotion. No real model fitting or portfolio returns.',prediction_replay='258 deterministic spaced/random row positions, not full numerical prediction replay')
    resume=BASE/'review_resume.json'
    if resume.exists():
        previous=json.loads(resume.read_text());require(sha256(ROOT/previous['previous_plan'])==previous['previous_plan_sha256'],'Prior audit plan changed')
        verify_files(ROOT,previous['reuse'])
        fingerprint['explicit_resumed_audit_sha256']=sha256(resume)
    dest=BASE/'audit_plan.json'
    if dest.exists():require(json.loads(dest.read_text())==fingerprint,'Audit plan changed; new version required')
    else:save(dest,fingerprint)
    return paths


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['statistics','fits','all'],default='all');parser.add_argument('--workers',type=int,default=12);a=parser.parse_args()
    paths=register();context();C['accepted']=pd.read_csv(ROOT/'data/processed/a_share_entitlements_v60/fit_acceptance.csv').set_index('id')
    if a.phase in ['statistics','all']:
        todo=[(x,y) for x in ['raw','rank','z'] for y in ['close5d','open5d'] if not (BASE/f'statistics/{x}_{y}.json').exists()]
        with ProcessPoolExecutor(max_workers=min(6,a.workers),mp_context=multiprocessing.get_context('fork')) as pool:results=list(pool.map(audit_stat,todo))
    if a.phase in ['fits','all']:
        require(all((BASE/f'statistics/{x}_{y}.json').exists() for x in ['raw','rank','z'] for y in ['close5d','open5d']),'Independent daily statistics missing')
        todo=[p for p in paths if not (BASE/'fits'/p.parent.name).with_suffix('.json').exists()]
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
            for i,result in enumerate(pool.map(audit_fit,todo)):
                if i%40==0 or result['status']=='FAIL':print('Model audit',i+1,'/',len(todo),result['id'],result['status'],result.get('error',''),flush=True)
        result=[json.loads((BASE/'fits'/p.parent.name).with_suffix('.json').read_text()) if (BASE/'fits'/p.parent.name).with_suffix('.json').exists() else json.loads((BASE/'fits'/p.parent.name).with_suffix('.failure.json').read_text()) for p in paths]
        failed=[r for r in result if r['status']!='PASS']
        save(BASE/'fit_acceptance.json',dict(status='FAIL' if failed else 'PASS',fits_checked=len(result),failed=len(failed),
            primary_forests_checked=sum(r.get('model') in ['rf','extratrees'] for r in result),forest_bootstrap_trees_replayed=sum(len(r.get('bootstrap_replays',[])) for r in result),
            all_forest_trees_structure_checked=sum(128 for r in result if 'bootstrap_replays' in r),
            prediction_samples=sum(r.get('prediction_samples',0) for r in result),new_fits=0,new_backtests=0,new_holdout_evaluations=0,
            date_weight_caveat='Forest equal-date sampling is in expectation; linear/boosting losses consume direct weights',
            certification='Saved-fit arithmetic and protocol only; not incremental alpha or full numerical retraining'))
        require(not failed,'Saved fit audit failures: '+str(len(failed)))
        print('All 958 saved fits PASS',flush=True)


if __name__=='__main__':main()
