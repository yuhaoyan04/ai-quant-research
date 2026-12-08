"""One authorized replay of the fixed audited recipe; no training or selection."""
import argparse,ast,json,multiprocessing,os,shutil,types,traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import joblib,numpy as np,pandas as pd,yaml
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files,source_migrations
from quant_research.holdout_authorization import evaluation_scope
from quant_research.model_audit_v76 import equal_date_weights,training_rows,replay_bootstrap

B=ROOT/'data/processed/a_share_final_replay_v78';OLD=ROOT/'data/processed/a_share_final_holdout_v66';CONFIG=ROOT/'config/final_replay_v78.yaml';SNAP=None


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


def original():
    plan=B/'preregistration.json'
    if plan.exists():return ROOT/json.loads(plan.read_text())['original_snapshot']
    return Path(json.loads((OLD/'active_snapshot.json').read_text())['path'])


def active_snapshot():
    pointer=B/'active_snapshot.json'
    path=ROOT/json.loads(pointer.read_text())['path'] if pointer.exists() else B/'snapshot'
    require(path.resolve().is_relative_to(B.resolve()),'Replay snapshot escapes final output')
    return path


def freeze():
    require(not (B/'delivery_release.json').exists(),'Final replay already sealed')
    scope=evaluation_scope(CONFIG,'2025-01-02','2026-11-25');cfg=yaml.safe_load(CONFIG.read_text());current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    parent=ROOT/cfg['parent_delivery'];require(sha256(parent)=='1d6b06b311c9619e1ecca86f5a7ea3002dd51340b52c52ea087785d6ccfff967','Audit77 parent changed')
    require(current['selected_strategy']['long_recipe']==cfg['long_recipe'],'Final long recipe differs from audited selection')
    old=json.loads((original()/'snapshot.json').read_text());models={}
    for f in sorted((OLD/'fits').glob('*/receipt.json')):
        r=json.loads(f.read_text());require(r['last_label_known']<'2025-01-01' and not r['holdout_labels_used'] and not r['holdout_observations_used'],'Model saw heldout labels/observations')
        models[str(f.relative_to(ROOT))]=sha256(f);models[str((f.parent/'model.joblib').relative_to(ROOT))]=r['model_sha256']
    require(len(models)==8,'Exactly four pre2025 models required');verify_files(ROOT,models)
    require({s['id'] for s in old['specs']}==set(cfg['primary_accounts']+cfg['diagnostic_accounts']+cfg['conditional_controls']),'Account set changed')
    record=dict(protocol_sha256=sha256(CONFIG),parent_sha256=sha256(parent),strategy=current['selected_strategy'],specs=old['specs'],models=models,
        original_snapshot=str(original().relative_to(ROOT)),original_snapshot_sha256=sha256(original()/'snapshot.json'),
        input_files=old['input_files'],first='2025-01-02',last='2026-11-25',sessions=459,initial_cash=100000000,
        new_training=False,selection_after_results=False,pristine_independent_test=False,source_sha256=sha256(__file__),
        known_changes='Nonfinite optimizer guard only; valid numerical behavior unchanged by prior audit',user_authorization=cfg['authorization'])
    B.mkdir(parents=True,exist_ok=True);plan=B/'preregistration.json'
    if plan.exists():
        prior=json.loads(plan.read_text());require({k:v for k,v in prior.items() if k!='source_sha256'}=={k:v for k,v in record.items() if k!='source_sha256'},'Frozen recipe,models,inputs or scope changed')
    else:save(plan,record)
    save(B/'authorization_scope.json',dict(config_sha256=scope['config_sha256'],first=record['first'],last=record['last'],retuning=False))
    return record


def predictions():
    plan=freeze();manifest=json.loads((OLD/'final_evaluation/inputs/manifest.json').read_text());inputs=OLD/'final_evaluation/inputs'
    verify_files(inputs,manifest['files']);keys=pd.read_parquet(inputs/'keys.parquet');x=np.load(inputs/'rank.npy',mmap_mode='r')
    require(len(keys)==2280693 and x.shape==(len(keys),61),'Frozen input shape differs')
    require(str(keys.trade_date.min())[:10]=='2025-01-02' and str(keys.trade_date.max())[:10]<='2026-11-25','Input outside final period')
    predmanifest=json.loads((OLD/'final_evaluation/predictions/manifest.json').read_text());verify_files(OLD/'final_evaluation/predictions',predmanifest['files'])
    from quant_research.close1d_baselines import daily_slices
    rows=[]
    for label in ['close5d','open5d']:
        vectors=[]
        for name in ['rf','extratrees']:
            folder=OLD/'fits'/f'{label}__{name}';r=json.loads((folder/'receipt.json').read_text());m=joblib.load(folder/'model.joblib');m.set_params(n_jobs=4)
            saved=np.load(OLD/f'final_evaluation/predictions/{label}__{name}.npy',mmap_mode='r');error=0.
            with threadpool_limits(limits=4):
                for a in range(0,len(x),65536):
                    b=min(a+65536,len(x));v=m.predict(x[a:b]).astype('float32');require(np.allclose(v,saved[a:b],rtol=1e-6,atol=1e-7),'Frozen model forecast mismatch');error=max(error,float(np.max(abs(v-saved[a:b]))))
            vectors.append(saved);rows.append(dict(label=label,model=name,rows=len(saved),max_prediction_error=error,last_label_known=r['last_label_known']))
        blend=np.load(OLD/f'final_evaluation/predictions/{label}__forest_rank.npy',mmap_mode='r')
        for sl in daily_slices(keys.trade_date.to_numpy()):
            n=sl.stop-sl.start;v=np.mean([2*(pd.Series(a[sl]).rank(method='average').to_numpy()-1)/max(1,n-1)-1 for a in vectors],axis=0)
            require(np.array_equal(v,blend[sl]),'Frozen ensemble stock/day order differs')
    save(B/'prediction_acceptance.json',dict(status='PASS',models=4,rows_per_model=len(x),comparisons=rows,all_pre2025=True,models_retrained=0,heldout_labels_used=False,source_sha256=sha256(__file__)))
    print('All four frozen evaluation forecasts independently replayed',flush=True)


def prepare_snapshot():
    plan=freeze();src=original();old=json.loads((src/'snapshot.json').read_text());moves=source_migrations(ROOT)
    verify_files(ROOT,old['implementation_sha256'],migrations=moves);verify_files(ROOT,old['input_files'])
    material=dict(old);material['implementation_sha256']={name:sha256(ROOT/name) for name in old['implementation_sha256']}
    material['implementation_sha256'][str(CONFIG.relative_to(ROOT))]=sha256(CONFIG)
    material.update(authorization_sha256=sha256(CONFIG),audited_parent_delivery_sha256=plan['parent_sha256'],replay_preregistration_sha256=sha256(B/'preregistration.json'))
    dest=B/'snapshot';(dest/'inputs').mkdir(parents=True,exist_ok=True)
    for name,expected in old['registry_files'].items():
        require(sha256(src/'inputs'/name)==expected,'Frozen registry changed');p=dest/'inputs'/name
        if not p.exists():shutil.copy2(src/'inputs'/name,p)
        require(sha256(p)==expected,'Replay registry differs')
    path=dest/'snapshot.json'
    if path.exists():require(json.loads(path.read_text())==material,'Replay execution sources changed; preserve failure and use new snapshot')
    else:save(path,material)
    return dest


def one(spec):
    import replay_final_holdout_engine_v66 as engine
    from strategy_signals_v63 import DIAGNOSTICS
    try:
        DIAGNOSTICS.clear();r=engine.attempt(spec);require(r['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT','Replay blocked: '+str(r))
        folder=engine.P/'accounts'/spec['id'];receipt=json.loads((folder/'receipt.json').read_text())
        if 'portfolio_diagnostics.parquet' not in receipt['files']:
            require(bool(DIAGNOSTICS),'Missing fresh optimizer provenance');pd.DataFrame(DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
            receipt['files']['portfolio_diagnostics.parquet']=sha256(folder/'portfolio_diagnostics.parquet');save(folder/'receipt.json',receipt)
        return dict(id=spec['id'],status='REPLAY_COMPLETE',receipt_sha256=sha256(folder/'receipt.json'))
    except Exception as exc:
        return dict(id=spec['id'],status='FAIL_RETAINED',error=str(exc),traceback=traceback.format_exc())


def replay(workers):
    plan=freeze();require(json.loads((B/'prediction_acceptance.json').read_text())['status']=='PASS','Forecasts not verified');snap=prepare_snapshot()
    import replay_final_holdout_v66 as binding
    binding.CONFIG=CONFIG;binding.setup(snap)
    with ProcessPoolExecutor(max_workers=min(4,workers),mp_context=multiprocessing.get_context('fork')) as pool:
        result=list(pool.map(one,plan['specs']))
    save(B/'replay_status.json',dict(accounts=4,results=result,failed_accounts_dropped=False,no_retuning=True))
    require(all(r['status']=='REPLAY_COMPLETE' for r in result),'A final account failed; review retained failures')


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['freeze','predictions','replay'],required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.phase=='freeze':freeze()
    elif a.phase=='predictions':predictions()
    else:replay(a.workers)


if __name__=='__main__':main()
