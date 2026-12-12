"""Transfer the same domain experiment to Ridge197; exact historical controls."""
import argparse,json,multiprocessing,shutil,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from build_factors_v82 import save
import replay_conditional_domain_v91 as replay
import run_development_v89 as logic

B=ROOT/'data/processed/a_share_conditional_ridge_v92';D=ROOT/'data/processed/a_share_conditional_domain_v91';F=replay.F


def specs():
    allowed={'control','pool_reference_global_rank','pool_retrained_m10_diagonal','pool_retrained_m20_diagonal'}
    return [dict(s,id=s['id'].replace('domain91__','ridge92__'),policy=s['name'],name='ridge_control' if s['name']=='control' else s['name'],
        model='ridge',family='ridge',factor_pool='prune90',input_factors=197) for s in replay.specs() if s['name'] in allowed]


def register(mode):
    sources=[Path(__file__),ROOT/'scripts/train_conditional_ridge_v92.py',ROOT/'scripts/replay_conditional_domain_v91.py',
        ROOT/'src/quant_research/portfolio_solver_v91.py',B/'plan.json',B/'fit_acceptance.json',D/'research_domain.npy',D/'development_domain.npy']
    for label in ['close5d','open5d']:
        for year in range(2020,2026):
            for pool in ['full','domain']:
                folder=B/f'fits/{label}__{year}__{pool}';r=json.loads((folder/'receipt.json').read_text())
                require(pd.Timestamp(r['last_known'])<pd.Timestamp(f'{year}-01-01') and not r['post2025_labels_used'],'Ridge maturity failure')
                for file in ['receipt.json','prediction.npy','model.joblib']:sources.append(folder/file)
    files={str(p.relative_to(ROOT)):sha256(p) for p in sources};matrix=specs();require(len(matrix)==48,'Wrong Ridge matrix')
    plan=dict(specs=matrix,files=files,source_sha256=sha256(__file__),observed_development=True,
        hypothesis='A framework improvement should transfer across nonlinear and regularized linear models.',
        same_pool_as_catboost=True,fees_capacity_corporate_actions_unchanged=True,independent_validation=False,
        selection='Apply the same five-cut paired robustness gate to each model; report all development outcomes, not a single maximum.')
    with (B/'execution_registration.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX);freeze_plan(B/'execution_plan.json',plan)
        for name in ['research_domain.npy','development_domain.npy']:
            if not (B/name).exists():shutil.copyfile(D/name,B/name)
            require(sha256(B/name)==sha256(D/name),'Model families use different domains')
        fcntl.flock(handle,fcntl.LOCK_UN)
    stage=B/('development' if mode=='development' else 'research');stage.mkdir(parents=True,exist_ok=True)
    jobs=[s for s in matrix if (s['cut'][:4]=='2025')==(mode=='development')]
    deps={str((replay.P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(replay.P/f'inputs/{k}.npy') for k in ['raw','rank','z']};deps.update(files)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,source_sha256=sha256(__file__),execution_plan_sha256=sha256(B/'execution_plan.json')))
    return stage,jobs


def one(s):
    r=replay.one(s)
    if replay.MODE=='research' and s['policy']=='control':
        folder=logic.physical.P/'accounts'/s['id'];n=pd.read_parquet(folder/'nav.parquet')
        old=pd.read_parquet(F/f'physical/accounts/modular82__{s["label"]}__{s["cut"][:4]}__prune90_ridge/nav.parquet')
        cols=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl']
        require(n.trade_date.equals(old.trade_date),'Ridge control calendars differ')
        error=float(np.max(abs(n[cols].to_numpy()-old[cols].to_numpy())));require(error==0,'Ridge control did not reproduce exactly')
        r['shadow_max_error']=error
    r.update(model='ridge',policy=s['policy'],factors=197)
    save(logic.physical.P/'accounts'/s['id']/'ridge_acceptance.json',r);return r


def main(mode,workers=12):
    require(__debug__,'Legacy physical simulation requires assertions');stage,jobs=register(mode)
    replay.B=B;replay.MODE=mode;replay.STAGE=stage
    for label in ['close5d','open5d']:
        for year in range(2020,2026):
            for retrained,pool in [(False,'full'),(True,'domain')]:
                folder=B/f'fits/{label}__{year}__{pool}';r=json.loads((folder/'receipt.json').read_text())
                replay.FORECAST[label,f'{year}-01-01',retrained]=(np.load(folder/'prediction.npy',mmap_mode='r'),r['first'],r['last'])
    replay.setup(mode,stage);rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks={pool.submit(one,s):s for s in jobs}
        for f in as_completed(tasks):
            try:
                r=f.result();rows.append(r);print('RIDGE AUDITED',len(rows),'/',len(tasks),r['label'],r['cut'],r['policy'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=tasks[f]['id'],error=repr(e)));print('RETAINED RIDGE FAILURE',failures[-1],flush=True)
            save(stage/'progress.json',dict(rows=rows,failures=failures,planned=len(tasks)))
    pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False);save(stage/'accounts_acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures,checked=len(rows)))
    require(not failures,'Ridge incomplete cases retained')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development'],required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args();main(a.mode,a.workers)
