"""Financial-field ablation: fixed price/volume risk rules, same dated ledger.

Three policies use no PE/PB/PS or financial proxy in their signal. The fourth
removes only the quality prior and still uses the original full-feature model.
"""
import argparse,json,multiprocessing,shutil,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import symmetric
from build_factors_v82 import save
import replay_conditional_domain_v91 as replay
import replay_capacity_universe_v96 as capacity
import run_development_v89 as logic

B=ROOT/'data/processed/a_share_price_only_v97';D=ROOT/'data/processed/a_share_conditional_domain_v91';F=replay.F;S=replay.S


def price_score(rank,names,model=None,model_weight=0.):
    col=lambda n:rank[:,names.index(n)]
    v=np.mean([col(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']],axis=0)
    out=-.25*v-.30*col('market_beta_60d')
    if model_weight:out=out+model_weight*symmetric(np.asarray(model,float))
    require(np.isfinite(out).all(),'Invalid price-only score');return out


def specs(mode):
    templates=[s for s in replay.specs() if s['name']=='control' and (s['cut'][:4]=='2025')==(mode=='development')]
    policies=[dict(name='price_only',model_weight=0.,adv_floor_cny=50000000,stock_cap=.03),
        dict(name='price_only_liquid',model_weight=0.,adv_floor_cny=250000000,stock_cap=.03),
        dict(name='price_only_diversified',model_weight=0.,adv_floor_cny=250000000,stock_cap=.015),
        dict(name='model_without_quality',model_weight=.2,adv_floor_cny=50000000,stock_cap=.03)]
    return [dict(s,**p,id=f'price97__{s["label"]}__{s["cut"][:4]}__{p["name"]}',pool=False,
        model='price_volume_rule' if not p['model_weight'] else 'catboost',input_factors=4 if not p['model_weight'] else 279) for s in templates for p in policies]


def register(mode):
    sources=[Path(__file__),ROOT/'scripts/replay_capacity_universe_v96.py',ROOT/'scripts/replay_conditional_domain_v91.py',D/'research_domain.npy',D/'development_domain.npy']
    for label in ['close5d','open5d']:
        sources.append(S/f'predictions/{label}.npy')
        for year in range(2020,2025):
            folder=F/f'fits/{label}__{year}__full__catboost__rank__median__tree';sources.extend([folder/'receipt.json',folder/'prediction.npy'])
    files={str(p.relative_to(ROOT)):sha256(p) for p in sources};matrix=specs('research')+specs('development')
    plan=dict(specs=matrix,files=files,new_fits=0,initial_screen_accounts=8,conditional_historical_accounts=40,
        financial_field_boundary='model_weight0 uses only three volatility ranks and market beta rank, plus price-based covariance/ADV/execution/status. model_without_quality still has financial model inputs.',
        screen='Both development labels gain>=.02 Sharpe vs frozen strategy,mean gross>=90%,CAGR>0,DD<=20%; only qualifying policies then receive all five historical cuts.',
        unchanged_execution=True,independent_validation=False,observed_development=True)
    with (B/'registration.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);freeze_plan(B/'plan.json',plan)
        for name in ['research_domain.npy','development_domain.npy']:
            if not (B/name).exists():shutil.copyfile(D/name,B/name)
            require(sha256(B/name)==sha256(D/name),'Context changed')
        fcntl.flock(f,fcntl.LOCK_UN)
    jobs=specs(mode)
    if mode=='research':
        qualified=json.loads((B/'screen_decision.json').read_text())['qualified'];jobs=[s for s in jobs if s['name'] in qualified];require(jobs,'No qualifying price-only policy')
    stage=B/('development' if mode=='development' else 'research');stage.mkdir(parents=True,exist_ok=True)
    deps={str((replay.P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(replay.P/f'inputs/{k}.npy') for k in ['raw','rank','z']};deps.update(files)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,source_sha256=sha256(__file__),parent_plan_sha256=sha256(B/'plan.json')))
    return stage,jobs


def predictions(s):
    old=None;first=0;last=len(replay.KEYS)
    if s['model_weight']:
        if s['cut'][:4]=='2025':old=np.load(S/f'predictions/{s["label"]}.npy',mmap_mode='r')
        else:
            folder=F/f'fits/{s["label"]}__{s["cut"][:4]}__full__catboost__rank__median__tree';r=json.loads((folder/'receipt.json').read_text());old=np.load(folder/'prediction.npy',mmap_mode='r');first,last=r['first'],r['last']
    out={}
    for day,sl in logic.physical.CTX['slices'].items():
        if str(day)<s['cut']:continue
        f=logic.risk.features(day);model=None
        if old is not None:
            require(first<=sl.start<sl.stop<=last,'Model ablation forecast extent');model=old[sl.start-first:sl.stop-first]
        score=price_score(f['rank'],f['names'],model,s['model_weight']);ids=replay.KEYS.security_id.iloc[sl].to_numpy();order=np.lexsort((ids,-score))
        out[day]=list(zip(ids[order],score[order]))
    return out


def main(mode,workers=8):
    require(__debug__,'Legacy physical simulation requires assertions');B.mkdir(parents=True,exist_ok=True);stage,jobs=register(mode)
    replay.B=B;replay.MODE=mode;replay.STAGE=stage;replay.setup(mode,stage);logic.physical.predictions_for=predictions;logic.physical.portfolio_weights=capacity.weights
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks={pool.submit(replay.one,s):s for s in jobs}
        for f in as_completed(tasks):
            s=tasks[f]
            try:
                r=f.result();r.update(model_weight=s['model_weight'],financial_inputs_used=bool(s['model_weight']));rows.append(r);print('PRICE AUDITED',len(rows),'/',len(tasks),r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=s['id'],error=repr(e)));print('RETAINED PRICE FAILURE',failures[-1],flush=True)
            save(stage/'progress.json',dict(rows=rows,failures=failures,planned=len(tasks)))
    pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False);save(stage/'accounts_acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures,checked=len(rows)))
    require(not failures,'Price-only cases retained for review')
    if mode=='development':
        f=pd.DataFrame(rows);baseline={'close5d':.8592684196718697,'open5d':.743292731268236};qualified=[]
        for name,g in f.groupby('variant'):
            if len(g)==2 and all(r.sharpe>=baseline[r.label]+.02 and r.mean_gross>=.9 and r.cagr>0 and r.max_drawdown<=.2 for r in g.itertuples()):qualified.append(name)
        freeze_plan(B/'screen_decision.json',dict(qualified=sorted(qualified),source_sha256=sha256(__file__),original_protocol_sha256=sha256(B/'plan.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development'],required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args();main(a.mode,a.workers)
