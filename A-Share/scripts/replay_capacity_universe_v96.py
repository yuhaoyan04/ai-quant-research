"""Capital-aware liquidity/position-cap screen, unchanged physical execution.

At1e8 capital, a3% sleeve position is about0.6m CNY. If a5min window trades5%
of daily value, its5% participation capacity is about0.25% of ADV: ~240m ADV
for a fresh0.6m order. Test250m/500m floors and1.5%/3% caps, not arbitrary grids.
This ratio is a sizing heuristic, not a claim about actual auction capacity.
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
from build_factors_v82 import save
import replay_conditional_domain_v91 as replay
import run_development_v89 as logic

B=ROOT/'data/processed/a_share_capacity_universe_v96';D=ROOT/'data/processed/a_share_conditional_domain_v91';F=replay.F;S=replay.S


def specs(mode):
    templates=[s for s in replay.specs() if s['name']=='control' and (s['cut'][:4]=='2025')==(mode=='development')]
    return [dict(s,id=f'capacity96__{s["label"]}__{s["cut"][:4]}__adv{int(adv/1e6)}_cap{int(cap*1000)}',
        name=f'adv{int(adv/1e6)}_cap{int(cap*1000)}',adv_floor_cny=adv,stock_cap=cap,pool=False,retrain=False,local_rank=False)
        for s in templates for adv in [250000000,500000000] for cap in [.015,.03]]


def register(mode):
    sources=[Path(__file__),ROOT/'scripts/replay_conditional_domain_v91.py',ROOT/'src/quant_research/convex_risk_weights.py',D/'research_domain.npy',D/'development_domain.npy']
    for label in ['close5d','open5d']:
        sources.append(S/f'predictions/{label}.npy')
        for year in range(2020,2025):
            folder=F/f'fits/{label}__{year}__full__catboost__rank__median__tree';sources.extend([folder/'receipt.json',folder/'prediction.npy'])
    files={str(p.relative_to(ROOT)):sha256(p) for p in sources};matrix=specs('research')+specs('development')
    plan=dict(specs=matrix,files=files,initial_screen_accounts=8,conditional_five_cut_accounts=40,no_new_fits=True,
        unchanged_execution=True,long_only_gross_target=.99,minimum_realized_average_gross=.9,
        selection='Already observed development screen: both labels gain>=.02 net Sharpe, positive CAGR,DD<=20%,gross>=90%; only passing paired policies then receive five-cut historical replay. No pristine validation claim.',
        heuristic='Known ADV250m/500m and per-sleeve name cap1.5%/3%; no future execution-window volume used to screen stocks.',independent_test=False)
    with (B/'registration.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);freeze_plan(B/'plan.json',plan)
        for name in ['research_domain.npy','development_domain.npy']:
            if not (B/name).exists():shutil.copyfile(D/name,B/name)
            require(sha256(B/name)==sha256(D/name),'Prepared context changed')
        fcntl.flock(f,fcntl.LOCK_UN)
    jobs=specs(mode)
    if mode=='research':
        accepted=json.loads((B/'screen_decision.json').read_text())['qualified'];jobs=[s for s in jobs if s['name'] in accepted]
        require(jobs,'No qualifying capacity policy; do not selectively replay failed candidates')
    stage=B/('development' if mode=='development' else 'research');stage.mkdir(parents=True,exist_ok=True)
    deps={str((replay.P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(replay.P/f'inputs/{k}.npy') for k in ['raw','rank','z']};deps.update(files)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,source_sha256=sha256(__file__),parent_plan_sha256=sha256(B/'plan.json')))
    return stage,jobs


def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    if not selected:return np.array([])
    require(direction==1 and kind=='minvar_turnover','Long-only capacity study')
    s=logic.SPEC;day=rows[selected[0]].trade_date;signal=logic.physical.CTX['previous'][day];require(signal<day,'Risk clock')
    f=logic.risk.features(signal);b,r,_=logic.risk_inputs(selected,f)
    p=[reference_quantity(sid,old_target,decision,'old_target')*rows[sid].decision_quote/max(1,budget) for sid in selected]
    w,info=risk_weights([scores[sid] for sid in selected],b,r,logic.risk.market_sigma(signal),p,
        turnover_cost=.0015,beta_cap=.65,name_cap=s['stock_cap'])
    require(w.max()<=s['stock_cap']+1e-7,'Capacity study name cap violated')
    info.update(kkt_stationarity=info['kkt_free_max_error'],kkt_primal=0.)
    logic.DIAGNOSTICS.append(dict(execution_date=day,feature_date=signal,**info));return w


def main(mode,workers=8):
    require(__debug__,'Legacy physical simulation requires assertions');B.mkdir(parents=True,exist_ok=True);stage,jobs=register(mode)
    replay.B=B;replay.MODE=mode;replay.STAGE=stage;replay.setup(mode,stage);logic.physical.portfolio_weights=weights
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks={pool.submit(replay.one,s):s for s in jobs}
        for f in as_completed(tasks):
            s=tasks[f]
            try:
                r=f.result();rows.append(r);print('CAPACITY AUDITED',len(rows),'/',len(tasks),r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=s['id'],error=repr(e)));print('RETAINED CAPACITY FAILURE',failures[-1],flush=True)
            save(stage/'progress.json',dict(rows=rows,failures=failures,planned=len(tasks)))
    pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False);save(stage/'accounts_acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures,checked=len(rows)))
    require(not failures,'Capacity cases retained for review')
    if mode=='development':
        f=pd.DataFrame(rows);qualified=[];baseline={'close5d':.8592684196718697,'open5d':.743292731268236}
        for name,g in f.groupby('variant'):
            if len(g)==2 and all(r.sharpe>=baseline[r.label]+.02 and r.mean_gross>=.9 and r.cagr>0 and r.max_drawdown<=.2 for r in g.itertuples()):qualified.append(name)
        freeze_plan(B/'screen_decision.json',dict(qualified=sorted(qualified),source_sha256=sha256(__file__),original_protocol_sha256=sha256(B/'plan.json'),observed_development=True))
        print('Capacity policies qualifying for five-cut replay',qualified,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development'],required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args();main(a.mode,a.workers)
