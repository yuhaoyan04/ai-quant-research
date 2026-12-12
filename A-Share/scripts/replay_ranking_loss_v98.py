"""Rank-loss comparison with the same200 or600 candidate allocation policies."""
import argparse,json,multiprocessing,shutil,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.convex_risk_weights import risk_weights
from quant_research.actual_inventory_cost import reference_quantity
from prepare_development_v89 import design
from build_factors_v82 import save
import replay_conditional_domain_v91 as replay
import run_development_v89 as logic

B=ROOT/'data/processed/a_share_ranking_loss_v98';D=ROOT/'data/processed/a_share_conditional_domain_v91'
VECTORS={};MODEL={}


def specs(confirm=False):
    templates=[s for s in replay.specs() if s['name']=='control']
    years=[2021,2022,2023,2024] if confirm else [2020,2025]
    methods=json.loads((B/'screen_decision.json').read_text())['qualified_methods'] if confirm else ['uniform','top_profit']
    return [dict(s,id=f'rank98__{s["label"]}__{s["cut"][:4]}__{m}__{policy}',name=m+'__'+policy,
        method=m,rank_portfolio=policy,names_total=200 if policy=='mixed200' else 600,
        pool=True,retrain=False,local_rank=True,cov='diagonal',alpha='old',cost='old_target',account=False,
        model='catboost_ranker',model_family='catboost_ranker',input_factors=279)
        for s in templates if int(s['cut'][:4]) in years for m in methods for policy in ['mixed200','pure_model600']]


def register(mode,confirm):
    files=[Path(__file__),ROOT/'scripts/train_ranking_loss_v98.py',ROOT/'src/quant_research/ranking_loss_v98.py',
        ROOT/'scripts/replay_conditional_domain_v91.py',B/'plan.json',D/'research_domain.npy',D/'development_domain.npy']
    allspecs=specs(confirm);methods=sorted({s['method'] for s in allspecs});years=sorted({int(s['cut'][:4]) for s in allspecs})
    for l in ['close5d','open5d']:
        for y in years:
            for m in methods:
                d=B/f'fits/{l}__{y}__{m}';r=json.loads((d/'receipt.json').read_text())
                require(pd.Timestamp(r['last_known'])<pd.Timestamp(f'{y}-01-01') and not r['post2025_labels_used'],'Ranking forecast is not mature')
                require(r['loss']=='PairLogit' and r['pair_certificate']['weighted_days']>0,'Incorrect ranking loss')
                files.extend([d/'receipt.json',d/'prediction.npy'])
    dependencies={str(p.relative_to(ROOT)):sha256(p) for p in files};resolved='confirmation_execution_plan.json' if confirm else 'initial_execution_plan.json'
    protocol=dict(specs=allspecs,files=dependencies,new_fits_in_execution=False,
        scope='Initial2020 continuous research plus previously observed2025 development; later cuts conditional.',
        promotion='Require both development labels Sharpe>=1.5,gross>=90%,CAGR>0,DD<=20% and both2020 continuous research positive,gross>=90% before spending on four extra cuts.',
        loss_comparison='Same domain,X,tree budget; pair weights replace ignored object weights. Report native RMSE comparators from V91/V95.',
        execution_unchanged=True,independent_test=False,all_trials_retained=True)
    with (B/'execution_registration.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);freeze_plan(B/resolved,protocol)
        for name in ['research_domain.npy','development_domain.npy']:
            if not (B/name).exists():shutil.copyfile(D/name,B/name)
            require(sha256(B/name)==sha256(D/name),'Ranking domain differs')
        fcntl.flock(f,fcntl.LOCK_UN)
    jobs=[s for s in allspecs if (s['cut'][:4]=='2025')==(mode=='development')]
    require(jobs,'No ranking jobs for requested scope')
    stage=B/('confirmation_research' if confirm else mode);stage.mkdir(parents=True,exist_ok=True)
    deps={str((replay.P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(replay.P/f'inputs/{k}.npy') for k in ['raw','rank','z']};deps.update(dependencies)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,source_sha256=sha256(__file__),resolved_plan_sha256=sha256(B/resolved)))
    return stage,jobs


def predictions(s):
    key=(s['label'],s['cut'],s['method'])
    if key not in VECTORS:
        d=B/f'fits/{s["label"]}__{s["cut"][:4]}__{s["method"]}';r=json.loads((d/'receipt.json').read_text());VECTORS[key]=(np.load(d/'prediction.npy',mmap_mode='r'),r['first'],r['last'])
    pred,first,last=VECTORS[key];out={};MODEL.clear()
    for day,sl in logic.physical.CTX['slices'].items():
        if str(day)<s['cut']:continue
        require(first<=sl.start<sl.stop<=last,'Ranker forecast/key extent')
        p=np.asarray(pred[sl.start-first:sl.stop-first],float);f=logic.risk.features(day);x=design(p,f['rank'],f['names']);ix=np.flatnonzero(replay.DOMAIN[sl])
        if not len(ix):continue
        m=symmetric(p[ix]);score=.2*m+.25*x[ix,1]-.25*x[ix,2]-.30*x[ix,3]
        ids=replay.KEYS.security_id.iloc[sl].to_numpy()[ix];MODEL[day]={sid:float(z) for sid,z in zip(ids,p[ix])};order=np.lexsort((ids,-score))
        out[day]=list(zip(ids[order],score[order]))
    return out


def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    if not selected:return np.array([])
    require(kind=='minvar_turnover' and direction==1,'Rank-loss study is long-only')
    spec=logic.SPEC;day=rows[selected[0]].trade_date;signal=logic.physical.CTX['previous'][day];require(signal<day,'Ranking execution clock')
    f=logic.risk.features(signal);b,r,_=logic.risk_inputs(selected,f)
    p=[reference_quantity(s,old_target,decision,'old_target')*rows[s].decision_quote/max(1,budget) for s in selected]
    values=[MODEL[signal][s] for s in selected] if spec['rank_portfolio']=='pure_model600' else [scores[s] for s in selected]
    w,info=risk_weights(values,b,r,logic.risk.market_sigma(signal),p,turnover_cost=.0015,beta_cap=.65,name_cap=.03)
    info.update(kkt_stationarity=info['kkt_free_max_error'],kkt_primal=0.);logic.DIAGNOSTICS.append(dict(execution_date=day,feature_date=signal,**info));return w


def screen():
    research=pd.read_csv(B/'research/metrics.csv');development=pd.read_csv(B/'development/metrics.csv');qualified=[];rows=[]
    for method in ['uniform','top_profit']:
        won=False
        for policy in ['mixed200','pure_model600']:
            name=method+'__'+policy;r=research.loc[research.variant.eq(name)];d=development.loc[development.variant.eq(name)]
            passed=len(r)==len(d)==2 and d.sharpe.ge(1.5).all() and d.mean_gross.ge(.9).all() and d.cagr.gt(0).all() and d.max_drawdown.le(.2).all() and r.cagr.gt(0).all() and r.mean_gross.ge(.9).all()
            rows.append(dict(method=method,policy=policy,passed=bool(passed)));won|=passed
        if won:qualified.append(method)
    freeze_plan(B/'screen_decision.json',dict(qualified_methods=qualified,rows=rows,source_sha256=sha256(__file__),no_threshold_changed=True))
    print('Ranking methods requiring full five-cut confirmation',qualified,flush=True)


def main(mode,workers=8,confirm=False):
    require(__debug__,'Legacy physical simulation requires assertions');stage,jobs=register(mode,confirm)
    replay.B=B;replay.MODE=mode;replay.STAGE=stage;replay.setup(mode,stage);logic.physical.predictions_for=predictions;logic.physical.portfolio_weights=weights
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks={pool.submit(replay.one,s):s for s in jobs}
        for f in as_completed(tasks):
            s=tasks[f]
            try:
                r=f.result();r.update(method=s['method'],rank_portfolio=s['rank_portfolio']);rows.append(r);print('RANK AUDITED',len(rows),'/',len(tasks),r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=s['id'],error=repr(e)));print('RETAINED RANK FAILURE',failures[-1],flush=True)
            save(stage/'progress.json',dict(rows=rows,failures=failures,planned=len(tasks)))
    pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False);save(stage/'accounts_acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures,checked=len(rows)))
    require(not failures,'Ranking accounts require review')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development']);p.add_argument('--workers',type=int,default=8);p.add_argument('--confirm',action='store_true');p.add_argument('--screen',action='store_true');a=p.parse_args()
    screen() if a.screen else main(a.mode,a.workers,a.confirm)
