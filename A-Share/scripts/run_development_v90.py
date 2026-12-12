"""Numerically stable continuation, with appended actual action calendars.

All V89 failed/complete attempts remain in their original directory. The old
fixed accounts and data are never changed. New target fits are a second batch
with the same predeclared portfolio contrasts and independent ledgers.
"""
import argparse,json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.portfolio_development_v90 import solve
from build_factors_v82 import save
import run_development_v89 as logic
import bind_development_v90 as binding

B=ROOT/'data/processed/a_share_development_v90';PREP=ROOT/'data/processed/a_share_development_v89'


def specs(targets=False):
    if not targets:return [dict(s,id=s['id'].replace('dev89__','dev90__')) for s in logic.specs()]
    base=[s for s in logic.specs() if s['name']=='qp_shadow']
    return [dict(s,id=f'dev90__{s["label"]}__Y_{t}_{c}',name=f'Y_{t}_{c}',trained_target=t,alpha='old',cov=c)
        for s in base for t in ['z','rank'] for c in ['diagonal','full']]


def register(targets):
    B.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'scripts/run_development_v89.py',ROOT/'scripts/bind_development_v90.py',
        ROOT/'src/quant_research/portfolio_development_v89.py',ROOT/'src/quant_research/portfolio_development_v90.py',
        ROOT/'src/quant_research/account_audit_v89.py',ROOT/'config/development_v89.yaml',
        ROOT/'requirements-development-v90.txt',PREP/'plan.json',PREP/'target_fit_plan.json',PREP/'preparation_acceptance.json']
    if (PREP/'calendar_inputs/manifest.json').exists():files.append(PREP/'calendar_inputs/manifest.json')
    for f in ['calibration.json','returns.npy','return_index.json','market_returns.npy','preparation_acceptance.json']:
        src=PREP/f;dest=B/f
        if not dest.exists():shutil.copyfile(src,dest)
        require(sha256(src)==sha256(dest),'Prepared data copy differs')
    if targets:
        require(json.loads((PREP/'target_fit_acceptance.json').read_text())['status']=='PASS','Target fits not yet complete')
        for label in ['close5d','open5d']:
            for t in ['z','rank']:
                folder=PREP/f'fits/{label}__{t}';r=json.loads((folder/'receipt.json').read_text())
                require(pd.Timestamp(r['last_label_known'])<pd.Timestamp('2025-01-01') and not r['post2025_labels_used'],'Transformed-target fit leakage')
                for name in ['receipt.json','prediction.npy','model.joblib']:files.append(folder/name)
        name='target_plan.json'
    else:name='plan.json'
    plan=dict(specs=specs(targets),implementation={str(p.relative_to(ROOT)):sha256(p) for p in files},
        unchanged_economic_objective=True,numerical_solver='clarabel==0.11.1',
        old_QP_failures_retained=True,unresolved_calendar_never_inferred=True,model_selection_on_observed_period=True,
        no_post2025_label_fitting=True,independent_holdout=False,
        planned_family_comparisons=30,selection='Largest minimum of close/open net Sharpe, both gross>=90%, both positive CAGR and maxDD<=20%; preserve old recipe if neither improves both clocks.',
        target='Both clocks net Sharpe>=1.5; goal is not guaranteed.',
        uncertainty='2000 common circular 20-session blocks, seed90; family max statistic over current 30 noncontrol cases; does not cover legacy search.')
    freeze_plan(B/name,plan);return plan


def setup(targets=False):
    logic.B=B;logic.binding=binding;logic.physical=binding.physical;logic.risk=binding.risk;logic.solve=solve
    binding.setup();logic.physical.predictions_for=logic.predictions;logic.physical.portfolio_weights=logic.weights
    ix=json.loads((B/'return_index.json').read_text());logic.RID={s:i for i,s in enumerate(ix['ids'])};logic.RDAY={s:i for i,s in enumerate(ix['dates'])}
    logic.RET=np.load(B/'returns.npy',mmap_mode='r');logic.MRET=np.load(B/'market_returns.npy',mmap_mode='r');logic.CAL=json.loads((B/'calibration.json').read_text())
    f=pd.read_parquet(logic.S/'market.parquet',columns=['trade_date','security_id','close','qfq_status'],filters=[('clock','=','close')])
    logic.RAW={(pd.Timestamp(r.trade_date).date(),r.security_id):(r.close,r.qfq_status) for r in f.itertuples()}
    if targets:
        dest=B/'target_physical';(dest/'inputs').mkdir(parents=True,exist_ok=True)
        for p in (B/'physical/inputs').iterdir():
            if not (dest/'inputs'/p.name).exists():shutil.copyfile(p,dest/'inputs'/p.name)
            require(sha256(p)==sha256(dest/'inputs'/p.name),'Target account registry differs')
        freeze_plan(dest/'snapshot.json',dict(parent_snapshot_sha256=sha256(B/'physical/snapshot.json'),
            parent_snapshot_path=str((B/'physical/snapshot.json').relative_to(ROOT)),
            target_plan_sha256=sha256(B/'target_plan.json'),implementation_sha256=sha256(__file__),development_period=True))
        logic.physical.P=dest


def one(s):
    source=logic.S/f'predictions/{s["label"]}.npy'
    if s.get('trained_target'):
        source=PREP/f'fits/{s["label"]}__{s["trained_target"]}/prediction.npy'
        receipt=json.loads(source.with_name('receipt.json').read_text())
        require(sha256(source)==receipt['files']['prediction.npy'],'Target forecasts changed')
    binding.PRED[s['label']]=np.load(source,mmap_mode='r')
    return logic.one(s)


def main(workers=12,targets=False,register_only=False):
    require(__debug__,'Legacy physical simulation requires assertions')
    plan=register(targets)
    if register_only:return
    require((PREP/'calendar_inputs/manifest.json').exists(),'Missing public calendar supplement')
    setup(targets);rows=[];failures=[];total=len(plan['specs'])
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(one,s):s for s in plan['specs']}
        for f in as_completed(futures):
            s=futures[f]
            try:
                r=f.result();rows.append(r);print('AUDITED',len(rows),'/',total,r['label'],r['variant'],'Sharpe',r['sharpe'],flush=True)
            except Exception as e:
                failures.append(dict(id=s['id'],error=repr(e)));print('RETAINED FAILURE',s['id'],repr(e),flush=True)
            save(B/('target_progress.json' if targets else 'progress.json'),dict(completed=len(rows),planned=total,rows=rows,failures=failures))
    name='target_accounts_acceptance.json' if targets else 'accounts_acceptance.json'
    save(B/name,dict(status='PASS' if not failures else 'REQUIRES_REVIEW',checked=len(rows),rows=rows,failures=failures,
        source_sha256=sha256(__file__),development_period=True,plan_sha256=sha256(B/('target_plan.json' if targets else 'plan.json'))))
    pd.DataFrame(rows).to_csv(B/('target_metrics.csv' if targets else 'metrics.csv'),index=False)
    require(not failures,'Incomplete accounts retained for review')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);p.add_argument('--targets',action='store_true');p.add_argument('--register-only',action='store_true')
    a=p.parse_args();main(a.workers,a.targets,a.register_only)
