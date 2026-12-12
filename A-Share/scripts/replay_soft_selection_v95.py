"""Replace hard top200 preselection with allocation over the known600 domain.

The candidate count is not the holdings count: convex risk, costs,3% caps and
actual matching still determine positions. Alpha and pool filtering are separate.
Both CatBoost279 and Ridge197 use their already frozen forecasts, no new fits.
"""
import argparse,json,multiprocessing,fcntl,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.convex_risk_weights import risk_weights
from quant_research.actual_inventory_cost import reference_quantity
from prepare_development_v89 import design
from build_factors_v82 import save
import replay_conditional_domain_v91 as replay
import run_development_v89 as logic

B=ROOT/'data/processed/a_share_soft_selection_v95';D=ROOT/'data/processed/a_share_conditional_domain_v91'
R=ROOT/'data/processed/a_share_conditional_ridge_v92';F=replay.F;S=replay.S
MODEL_PRED={};VECTORS={}


def variants():
    return [dict(name='wide_mixed',retrained=False,alpha_source='mixed',turnover_cost=.0015),
        dict(name='wide_model',retrained=False,alpha_source='model',turnover_cost=.0015),
        dict(name='wide_retrained_model',retrained=True,alpha_source='model',turnover_cost=.0015),
        dict(name='wide_retrained_cost30',retrained=True,alpha_source='model',turnover_cost=.003)]


def specs():
    templates=[s for s in replay.specs() if s['name']=='control']
    return [dict(s,**{k:v for k,v in v.items() if k!='turnover_cost'},turnover_cost=v['turnover_cost'],
        id=f'wide95__{family}__{s["label"]}__{s["cut"][:4]}__{v["name"]}',model_family=family,model=family,
        names_total=600,retain_multiple=2,input_factors=279 if family=='catboost' else 197,
        pool=True,alpha='old',cov='diagonal',cost='old_target',account=False)
        for s in templates for family in ['catboost','ridge'] for v in variants()]


def source(family,label,year,retrained):
    if family=='ridge':d=R/f'fits/{label}__{year}__{"domain" if retrained else "full"}'
    elif retrained:d=D/f'fits/{label}__{year}'
    else:d=S/f'fits/{label}' if year==2025 else F/f'fits/{label}__{year}__full__catboost__rank__median__tree'
    receipt=json.loads((d/'receipt.json').read_text());known=receipt.get('last_known',receipt.get('last_label_known'))
    require(pd.Timestamp(known)<pd.Timestamp(f'{year}-01-01'),'Unmature model in wide allocation')
    p=S/f'predictions/{label}.npy' if family=='catboost' and not retrained and year==2025 else d/'prediction.npy'
    return d,receipt,p


def register(mode):
    sources=[Path(__file__),ROOT/'scripts/replay_conditional_domain_v91.py',D/'fit_acceptance.json',R/'fit_acceptance.json',
        D/'research_domain.npy',D/'development_domain.npy',ROOT/'src/quant_research/convex_risk_weights.py']
    for family in ['catboost','ridge']:
        for label in ['close5d','open5d']:
            for year in range(2020,2026):
                for trained in [False,True]:
                    d,r,p=source(family,label,year,trained);sources.extend([d/'receipt.json',p])
    files={str(p.relative_to(ROOT)):sha256(p) for p in sources};matrix=specs();require(len(matrix)==96,'Wrong soft-selection matrix')
    plan=dict(specs=matrix,files=files,cutoffs=list(range(2020,2026)),new_fits=0,execution_accounts=96,
        hypothesis='Candidate-conditioned IC stays positive, but top200 blended-score filtering can remove model opportunities. Optimize across all600 independently of alpha.',
        alpha='Original20bp symmetric rank proxy. Either same blended score or pure model forecast; same diagonal+market covariance and beta/name limits.',
        unchanged='1e8, long-only99%, five sleeves,3% name cap,.65 beta cap,10% resize band,5% participation,.5 impact, actual cash/share action ledger and dated fees.',
        selection='Same paired five-cut robustness gate; previously seen2025-26 only development, never independent testing.',observed_development=True)
    with (B/'execution_registration.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);freeze_plan(B/'plan.json',plan)
        for name in ['research_domain.npy','development_domain.npy']:
            if not (B/name).exists():shutil.copyfile(D/name,B/name)
            require(sha256(B/name)==sha256(D/name),'Changed candidate domain')
        fcntl.flock(f,fcntl.LOCK_UN)
    stage=B/('development' if mode=='development' else 'research');stage.mkdir(parents=True,exist_ok=True)
    jobs=[s for s in matrix if (s['cut'][:4]=='2025')==(mode=='development')]
    deps={str((replay.P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(replay.P/f'inputs/{k}.npy') for k in ['raw','rank','z']};deps.update(files)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,source_sha256=sha256(__file__),parent_plan_sha256=sha256(B/'plan.json')))
    return stage,jobs


def predictions(s):
    key=(s['model_family'],s['label'],s['cut'],s['retrained'])
    if key not in VECTORS:
        d,r,p=source(s['model_family'],s['label'],int(s['cut'][:4]),s['retrained']);v=np.load(p,mmap_mode='r')
        first=0 if s['cut'][:4]=='2025' else r['first'];last=len(v) if first==0 else r['last'];VECTORS[key]=(v,first,last)
    v,first,last=VECTORS[key];out={};MODEL_PRED.clear()
    for day,sl in logic.physical.CTX['slices'].items():
        if str(day)<s['cut']:continue
        require(first<=sl.start<sl.stop<=last,'Wide forecast/key extent differs')
        p=np.asarray(v[sl.start-first:sl.stop-first],float);f=logic.risk.features(day);x=design(p,f['rank'],f['names']);ix=np.flatnonzero(replay.DOMAIN[sl])
        if not len(ix):continue
        score=.2*x[ix,0]+.25*x[ix,1]-.25*x[ix,2]-.30*x[ix,3];ids=replay.KEYS.security_id.iloc[sl].to_numpy()[ix]
        MODEL_PRED[day]={sid:float(z) for sid,z in zip(ids,p[ix])};order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out


def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    if not selected:return np.array([])
    require(kind=='minvar_turnover' and direction==1,'Wide allocation is long-only')
    s=logic.SPEC;day=rows[selected[0]].trade_date;signal=logic.physical.CTX['previous'][day];require(signal<day,'Invalid wide clock')
    f=logic.risk.features(signal);b,r,_=logic.risk_inputs(selected,f);ms=logic.risk.market_sigma(signal)
    p=[reference_quantity(sid,old_target,decision,'old_target')*rows[sid].decision_quote/max(1,budget) for sid in selected]
    alpha=[MODEL_PRED[signal][sid] for sid in selected] if s['alpha_source']=='model' else [scores[sid] for sid in selected]
    w,info=risk_weights(alpha,b,r,ms,p,turnover_cost=s['turnover_cost'],beta_cap=.65,name_cap=.03)
    info.update(kkt_stationarity=info['kkt_free_max_error'],kkt_primal=0.)
    logic.DIAGNOSTICS.append(dict(execution_date=day,feature_date=signal,**info));return w


def main(mode,workers=12):
    require(__debug__,'Legacy physical simulation requires assertions');B.mkdir(parents=True,exist_ok=True);stage,jobs=register(mode)
    replay.B=B;replay.MODE=mode;replay.STAGE=stage;replay.setup(mode,stage);logic.physical.predictions_for=predictions;logic.physical.portfolio_weights=weights
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks={pool.submit(replay.one,s):s for s in jobs}
        for f in as_completed(tasks):
            s=tasks[f]
            try:
                r=f.result();r.update(model_family=s['model_family']);rows.append(r);print('WIDE AUDITED',len(rows),'/',len(tasks),s['model_family'],r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=s['id'],error=repr(e)));print('RETAINED WIDE FAILURE',failures[-1],flush=True)
            save(stage/'progress.json',dict(rows=rows,failures=failures,planned=len(tasks)))
    pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False);save(stage/'accounts_acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',checked=len(rows),rows=rows,failures=failures))
    require(not failures,'Wide-allocation incomplete cases retained')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development'],required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args();main(a.mode,a.workers)
