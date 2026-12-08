"""Read-only research ledger and full prediction replay. No reserved outcomes."""
import argparse,json,multiprocessing,os,traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files,source_migrations
from quant_research.account_audit_v77 import reconcile,metrics,close

B=ROOT/'data/processed/a_share_remaining_audit_v77';P=ROOT/'data/processed/a_share_end_to_end_v60';C={}


def save(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(record,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


def identity():return sha256(__file__)+':'+sha256(ROOT/'src/quant_research/account_audit_v77.py')


def inventory():
    B.mkdir(parents=True,exist_ok=True);require(not (B/'delivery_release.json').exists(),'Remaining audit sealed')
    parent=ROOT/'data/processed/a_share_model_integrity_v76/delivery_release.json'
    require(sha256(parent)=='008f8ddbe8f0621589cc968805e67f88f38cb1616a4f63d77a37c5996ce436a8','Model76 parent changed')
    old=ROOT/'data/processed/a_share_account_risk_v74/delivery_release.json';parentfiles=json.loads(parent.read_text())['files']
    require(sha256(old)==parentfiles[str(old.relative_to(ROOT))],'Historical account graph changed')
    files=json.loads(old.read_text())['files'];accounts=[];reserved=[]
    for name in files:
        if '/accounts/' not in name or not name.endswith('/receipt.json'):continue
        (reserved if '/a_share_final_holdout_v66/' in name else accounts).append(name)
    require(len(accounts)==1110 and len(reserved)==4,'Historical account inventory changed')
    fits=sorted(str(p.relative_to(ROOT)) for p in P.glob('fits/*/receipt.json'));require(len(fits)==958,'Fit inventory changed')
    record=dict(parent_sha256=sha256(parent),account_manifest_sha256=sha256(old),accounts=sorted(accounts),reserved_accounts_metadata_only=sorted(reserved),fits=fits,
        research_end_exclusive='2025-01-01',new_strategy_backtests=0,new_holdout_evaluations=0,diagnostic_linear_solves=10)
    plan=B/'plan.json'
    if plan.exists():require(json.loads(plan.read_text())==record,'Audit inventory/protocol changed')
    else:save(plan,record)
    C['account_files']=files
    return record


def readflows(folder):
    f=[pd.read_parquet(folder/(name+'.parquet')) for name in ['actions','rights']];f=[x for x in f if not x.empty]
    if not f:return pd.DataFrame()
    result=pd.concat(f,ignore_index=True)
    for key in ['cash_delta','inventory_delta','cash_claim_delta','stock_claim_delta','deposit_delta']:
        if key not in result:result[key]=0.
        result[key]=result[key].fillna(0)
    return result


def account_one(name):
    out=B/'accounts'/Path(name).parent.parent.parent.name/Path(name).parent.parent.name/(Path(name).parent.name+'.json')
    try:
        source=ROOT/name;folder=source.parent;r=json.loads(source.read_text());spec=r['spec']
        require(not r.get('holdout_accessed',False),'Reserved account forbidden')
        require(str(spec.get('start',spec.get('cut','2020-01-01')))<'2025-01-01','Reserved spec forbidden')
        expected=C['account_files'];require(sha256(source)==expected[name],'Receipt differs from sealed account graph')
        deps={str((folder/n).relative_to(ROOT)):h for n,h in r['files'].items()}
        for n,h in deps.items():require(expected.get(n)==h,'Account file not bound to sealed receipt: '+n)
        verify_files(ROOT,deps,workers=1)
        nav=pd.read_parquet(folder/'nav.parquet');pos=pd.read_parquet(folder/'positions.parquet');fills=pd.read_parquet(folder/'fills.parquet');claims=pd.read_parquet(folder/'claims.parquet');sleeves=pd.read_parquet(folder/'sleeves.parquet');flows=readflows(folder)
        errors=reconcile(nav,pos,fills,claims,flows,sleeves);stat=metrics(nav.nav,nav.trade_date)
        for key,value in stat.items():
            if value is None:require(r['result'][key] is None,'Calmar null mismatch')
            else:require(abs(value-r['result'][key])<2e-9,'Metric mismatch '+key)
        if not fills.empty:
            cap=fills.groupby(['trade_date','security_id']).agg(shares=('shares','sum'),volume=('window_volume','first'))
            require((cap.shares<=np.floor(float(spec.get('participation',.05))*cap.volume)).all(),'Participation cap exceeded')
            clock='09:25:00' if spec['label']=='open5d' else '14:55:00'
            require(pd.to_datetime(fills.fill_at).dt.strftime('%H:%M:%S').eq(clock).all(),'Wrong fill clock')
        if spec['direction']=='long':require((pos.shares>=0).all() and nav.short_weight.eq(0).all() and nav.borrow_fee.eq(0).all(),'Hidden short/borrow in long strategy')
        diagnostics=pd.read_parquet(folder/'portfolio_diagnostics.parquet') if (folder/'portfolio_diagnostics.parquet').exists() else pd.DataFrame()
        finite_input_checks=0
        if not diagnostics.empty and 'market_sigma' in diagnostics:
            require(np.isfinite(diagnostics.market_sigma).all(),'Nonfinite historical optimizer market sigma');finite_input_checks=len(diagnostics)
        events=pd.read_parquet(folder/'events.parquet');partial=int(((events.filled>0)&(events.filled<events.requested)).sum()) if not events.empty else 0
        result=dict(status='PASS',id=spec['id'],folder=str(folder.relative_to(ROOT)),source_identity=identity(),receipt_sha256=sha256(source),files=deps,days=len(nav),positions=len(pos),fills=len(fills),partial_events=partial,
            diagnostics_finite=finite_input_checks,errors=errors,metrics=stat,label=spec['label'],direction=spec['direction'],variant=spec.get('variant'),margin_deficit_days=int(nav.margin_deficit.gt(.02).sum()),
            historical_version=folder.parent.parent.name,current_strategy_control=('a_share_account_risk_v74' in str(folder) and spec.get('variant')=='control'),new_backtests=0)
    except Exception as exc:result=dict(status='FAIL',path=name,error=str(exc),traceback=traceback.format_exc(),source_identity=identity())
    save(out,result);return result


def prediction_one(name):
    source=ROOT/name;r=json.loads(source.read_text());folder=source.parent;out=B/'predictions'/(folder.name+'.json')
    try:
        require(not r['holdout_accessed'] and r['task'][6]<='2025-01-01','Prediction boundary')
        _,model,x,*_=r['task'];matrix=np.load(P/f'inputs/{x}.npy',mmap_mode='r');pred=np.load(folder/'prediction.npy',mmap_mode='r');first=r['first'];last=r['last']
        accepted=json.loads((ROOT/'data/processed/a_share_model_integrity_v76/fits'/(folder.name+'.json')).read_text())
        require(sha256(folder/'prediction.npy')==accepted['prediction_sha256'],'Prediction changed since V76')
        mp=folder/'model.joblib';weights=None
        if mp.exists():
            require(sha256(mp)==accepted['model_sha256'],'Model changed since V76');m=joblib.load(mp)
            if not isinstance(m,dict) and hasattr(m,'n_jobs'):m.set_params(n_jobs=1)
        else:
            require(sha256(folder/'factor_weights.csv')==accepted['model_sha256'],'Weights changed since V76');weights=pd.read_csv(folder/'factor_weights.csv').weight.to_numpy();matrix=np.load(P/f'inputs/{"z" if model.startswith("z_") else "rank"}.npy',mmap_mode='r')
        maxerr=0.;chunks=0
        with threadpool_limits(limits=1):
            for a in range(first,last,32768):
                b=min(last,a+32768);xx=matrix[a:b]
                if weights is not None:actual=xx@weights
                elif isinstance(m,dict):actual=xx@m['coefficients'][1:]+m['coefficients'][0]
                elif model=='catboost':actual=m.predict(xx,thread_count=1)
                else:actual=m.predict(xx)
                actual=np.asarray(actual,dtype=np.float32);saved=pred[a-first:b-first]
                require(np.allclose(actual,saved,rtol=1e-6,atol=1e-7),'Full prediction mismatch')
                maxerr=max(maxerr,float(np.max(np.abs(actual-saved),initial=0)));chunks+=1
        result=dict(status='PASS',id=folder.name,rows=len(pred),chunks=chunks,max_abs_error=maxerr,model=model,source_identity=identity(),prediction_sha256=accepted['prediction_sha256'],new_fits=0)
    except Exception as exc:result=dict(status='FAIL',id=folder.name,error=str(exc),traceback=traceback.format_exc(),source_identity=identity())
    save(out,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['accounts','predictions'],required=True);p.add_argument('--workers',type=int,default=24);a=p.parse_args();plan=inventory()
    folder=B/a.phase;old={}
    if folder.exists():
        for f in folder.rglob('*.json'):
            r=json.loads(f.read_text())
            if r.get('status')=='PASS' and r.get('source_identity')==identity():old[r['folder']+'/receipt.json' if a.phase=='accounts' else str((P/'fits'/r['id']/'receipt.json').relative_to(ROOT))]=r
    todo=[n for n in plan[a.phase if a.phase=='accounts' else 'fits'] if n not in old]
    fn=account_one if a.phase=='accounts' else prediction_one;result=list(old.values())
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for i,r in enumerate(pool.map(fn,todo)):
            result.append(r)
            if i%25==0 or r['status']=='FAIL':print(a.phase,i+1,'/',len(todo),r.get('id',r.get('path')),r['status'],r.get('error',''),flush=True)
    failures=[r for r in result if r['status']!='PASS'];save(B/f'{a.phase}_acceptance.json',dict(status='FAIL' if failures else 'PASS',records=len(result),failures=failures,rows=sum(r.get('rows',0) for r in result),source_identity=identity(),new_holdout_evaluations=0,new_strategy_backtests=0))
    require(not failures,a.phase+' failures: '+str(len(failures)))


if __name__=='__main__':main()
