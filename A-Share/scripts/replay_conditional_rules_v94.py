"""Conditional factor-IC branch; reuse already paired controls, execute48 new cases."""
import argparse,json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from prepare_development_v89 import design
from prepare_conditional_rules_v94 import FACTORS
from build_factors_v82 import save
import replay_conditional_domain_v91 as replay
import run_development_v89 as logic

B=ROOT/'data/processed/a_share_conditional_rules_v94';D=ROOT/'data/processed/a_share_conditional_domain_v91';F=replay.F;S=replay.S
RANK=None;COLS=None;COEFFICIENTS=None


def specs():
    templates=[s for s in replay.specs() if s['name']=='control']
    return [dict(s,id=s['id'].replace('domain91__','rules94__').replace('__control','__'+name),name=name,pool=name!='control',
        retrain=False,local_rank=False,cov='diagonal',rule=name,model='factor_ic_rule' if name not in ['control','pool_reference'] else 'catboost')
        for s in templates for name in ['control','pool_reference','equal_rule','ic_rule','recent5_ic_rule','hybrid_ic_rule']]


def register(mode):
    sources=[Path(__file__),ROOT/'scripts/prepare_conditional_rules_v94.py',ROOT/'scripts/replay_conditional_domain_v91.py',
        B/'plan.json',B/'weights.json',B/'fit_acceptance.json',D/'research_domain.npy',D/'development_domain.npy']
    for l in ['close5d','open5d']:
        sources.append(S/f'predictions/{l}.npy')
        for y in range(2020,2025):
            folder=F/f'fits/{l}__{y}__full__catboost__rank__median__tree';sources.extend([folder/'receipt.json',folder/'prediction.npy'])
    files={str(p.relative_to(ROOT)):sha256(p) for p in sources};matrix=specs();require(len(matrix)==72,'Unexpected rule matrix')
    plan=dict(specs=matrix,files=files,design_cases=72,new_replays=48,registered_control_reuses=24,
        reused_controls='Original sealed CatBoost accounts and identical V91 ex-ante600 pool-reference accounts; exact receipts resolved before final acceptance.',
        rule='Within-pool ranks, pre-cut mature equal-date IC directions/weights; prior coefficients unchanged.',
        no_parameter_search=True,no_post2025_label_fit=True,observed_development=True,independent_validation=False)
    import fcntl
    with (B/'execution_registration.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);freeze_plan(B/'execution_plan.json',plan)
        for name in ['research_domain.npy','development_domain.npy']:
            if not (B/name).exists():shutil.copyfile(D/name,B/name)
            require(sha256(B/name)==sha256(D/name),'Changed common candidate domain')
        fcntl.flock(f,fcntl.LOCK_UN)
    stage=B/('development' if mode=='development' else 'research');stage.mkdir(parents=True,exist_ok=True)
    jobs=[s for s in matrix if (s['cut'][:4]=='2025')==(mode=='development') and s['name'] not in ['control','pool_reference']]
    deps={str((replay.P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(replay.P/f'inputs/{k}.npy') for k in ['raw','rank','z']};deps.update(files)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,source_sha256=sha256(__file__),execution_plan_sha256=sha256(B/'execution_plan.json')))
    return stage,jobs


def old_forecast(s):
    key=(s['label'],s['cut'])
    if key not in replay.FORECAST:
        year=int(s['cut'][:4])
        if year==2025:v=np.load(S/f'predictions/{s["label"]}.npy',mmap_mode='r');first,last=0,len(v)
        else:
            folder=F/f'fits/{s["label"]}__{year}__full__catboost__rank__median__tree';r=json.loads((folder/'receipt.json').read_text());v=np.load(folder/'prediction.npy',mmap_mode='r');first,last=r['first'],r['last']
        replay.FORECAST[key]=(v,first,last)
    return replay.FORECAST[key]


def predictions(s):
    old,first,last=old_forecast(s);out={};window='recent5' if s['rule']=='recent5_ic_rule' else 'all'
    record=COEFFICIENTS[s['label']+'__'+s['cut'][:4]][window]
    require(pd.Timestamp(record['last_label_known'])<pd.Timestamp(s['cut']),'Rule weights used future labels')
    coef=np.array(record['equal' if s['rule']=='equal_rule' else 'ic'])
    for day,sl in logic.physical.CTX['slices'].items():
        if str(day)<s['cut']:continue
        require(first<=sl.start<sl.stop<=last,'Rule forecast extent differs')
        f=logic.risk.features(day);p=np.asarray(old[sl.start-first:sl.stop-first],float);x=design(p,f['rank'],f['names'])
        ix=np.flatnonzero(replay.DOMAIN[sl]);
        if not len(ix):continue
        r=rankdata(np.asarray(RANK[sl][:,COLS][ix],float),axis=0);r=2*(r-1)/max(1,len(ix)-1)-1
        u=r@coef;model=.1*x[ix,0]+.1*u if s['rule']=='hybrid_ic_rule' else .2*u
        score=model+.25*x[ix,1]-.25*x[ix,2]-.30*x[ix,3]
        ids=replay.KEYS.security_id.iloc[sl].to_numpy()[ix];order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out


def main(mode,workers=12):
    global RANK,COLS,COEFFICIENTS
    require(__debug__,'Legacy physical simulation requires assertions');stage,jobs=register(mode);replay.B=B;replay.MODE=mode;replay.STAGE=stage
    replay.setup(mode,stage);logic.physical.predictions_for=predictions
    source=F if mode=='research' else S;RANK=np.load(source/'inputs/rank.npy',mmap_mode='r')
    names=json.loads((F/'inputs/manifest.json').read_text())['factor_columns'];COLS=[names.index(n) for n in FACTORS];COEFFICIENTS=json.loads((B/'weights.json').read_text())
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(replay.one,s):s for s in jobs}
        for f in as_completed(futures):
            try:
                r=f.result();rows.append(r);print('RULE AUDITED',len(rows),'/',len(jobs),r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=futures[f]['id'],error=repr(e)));print('RETAINED RULE FAILURE',failures[-1],flush=True)
            save(stage/'progress.json',dict(rows=rows,failures=failures,planned=len(jobs)))
    pd.DataFrame(rows).to_csv(stage/'metrics.csv',index=False);save(stage/'accounts_acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures,checked=len(rows)))
    require(not failures,'Rule incomplete cases retained')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development'],required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args();main(a.mode,a.workers)
