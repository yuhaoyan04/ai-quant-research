"""Predeclared paired long/long-short research, with full loan-account auditing."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed,ThreadPoolExecutor
import fcntl,json,multiprocessing,os,traceback
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan,verify_cached_bundle
from fit_rich_factor_study import write_json
from replay_strategy_v62 import physical,setup,verify_execution_inputs
from audit_strategy_account_v62 import audit,load_raw_context
from research_end_to_end_v51 import P as FITS,task_id

CONFIG=ROOT/'config/strategy_optimization_v62.yaml'


def planned_specs():
    cfg=yaml.safe_load(CONFIG.read_text())
    assert not cfg['holdout_accessed'] and cfg['research_end_exclusive']=='2025-01-01'
    result=[]
    def add(group,variant,signal,label,cut,direction,**extra):
        result.append(dict(id=f'{group}__{label}__{signal}__{cut}__{direction}__{variant}',
            signal=signal,model=signal,group=group,variant=variant,label=label,cut=f'{cut}-01-01',
            start=f'{cut}-01-01',direction=direction,kind='fold_safe_blend',x='rank',y='median',
            names_total=200,retain_multiple=2,resize_band=.1,weights='equal',borrow_rate=.08,
            short_pool='liquid',**extra))
    for label in cfg['labels']:
        for cut in cfg['folds']:
            for signal in cfg['signals']:
                for direction in cfg['directions']:add('main','default',signal,label,cut,direction)
            for signal in cfg['holding_signals']:
                for variant,options in cfg['holding_variants'].items():
                    for direction in cfg['directions']:
                        # Start from the complete default spec, then replace one bundle.
                        add('holding',variant,signal,label,cut,direction)
                        result[-1].update(options)
                for rate in cfg['borrow']['stress_annual_rates']:
                    add('borrow',f'rate{rate:g}',signal,label,cut,'long_short')
                    result[-1]['borrow_rate']=rate
                add('borrow_pool','broad',signal,label,cut,'long_short')
                result[-1]['short_pool']='broad'
    assert len(result)==380 and len({s['id'] for s in result})==380
    return result


def checked_forecasts():
    acceptance=ROOT/'data/processed/a_share_entitlements_v60/fit_acceptance.json'
    receipt=json.loads(acceptance.read_text());assert receipt['fits_checked']==958 and not receipt['holdout_outcomes_accessed']
    table=acceptance.with_suffix('.csv');assert digest(table)==receipt['acceptance_sha256']
    byid={r['id']:r for r in pd.read_csv(table).to_dict('records')}
    files={}
    for label in ('close5d','open5d'):
        for year in range(2020,2025):
            for model in ('extratrees','rf','xgb','catboost','ridge','rank_equal_direction'):
                fid=task_id((label,model,'rank','median','2010-01-01',f'{year}-01-01','2025-01-01','core'))
                folder=FITS/'fits'/fid;row=byid[fid]
                assert digest(folder/'receipt.json')==row['receipt_sha256']
                assert digest(folder/'prediction.npy')==row['prediction_sha256']
                files[fid]=dict(receipt=row['receipt_sha256'],predictions=row['prediction_sha256'])
                if model=='rank_equal_direction':files[fid]['train_only_IC']=digest(folder/'factor_weights.csv')
    return dict(acceptance_sha256=digest(acceptance),forecasts=files)


def one(spec):
    try:
        result=physical.attempt(spec)
        if result['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT':
            folder=physical.P/'accounts'/spec['id']
            old=folder/'physical_accounting_acceptance.json'
            previous=json.loads(old.read_text()) if old.exists() else {}
            if previous.get('receipt_sha256')==digest(folder/'receipt.json') and previous.get('source_sha256')==digest(ROOT/'scripts/audit_strategy_account_v62.py'):
                result['accounting_audit']=previous
            else:result['accounting_audit']=audit(folder)
            result['status']='SIGNED_ACCOUNT_AND_FINANCING_AUDITED'
        return dict(id=spec['id'],**result)
    except Exception as error:
        return dict(id=spec['id'],spec=spec,status='FAILED_RETAINED_FOR_REVIEW',error=repr(error),traceback=traceback.format_exc(),holdout_accessed=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=48)
    p.add_argument('--matrix',choices=('pilot','all'),default='all');a=p.parse_args()
    specs=planned_specs();forecasts=checked_forecasts()
    setup();deps=verify_execution_inputs()
    plan=dict(specs=specs,forecasts=forecasts,config_sha256=digest(CONFIG),source_sha256=digest(__file__),
        snapshot_sha256=digest(physical.P/'snapshot.json'),dependencies_sha256=digest(physical.P/'execution_input_dependencies.json'),
        auditor_sha256=digest(ROOT/'scripts/audit_strategy_account_v62.py'),holdout_accessed=False,
        failed_accounts_dropped=False,preregistered_before_new_outcomes=True)
    freeze_plan(physical.P/'experiment_plan.json',plan)
    if a.matrix=='pilot':
        ids={('main','et','close5d','long',2020),('main','forest_rank','close5d','long_short',2024),
             ('main','forest_rank','open5d','long_short',2024),('holding','defensive','close5d','long_short',2020)}
        specs=[s for s in specs if (s['group'],s['signal'],s['label'],s['direction'],int(s['cut'][:4])) in ids
            and (s['group']!='holding' or s['variant']=='proximal100')]
        assert len(specs)==4
    load_raw_context()
    lock=(physical.P/'.account_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[];print('Predeclared signed study',len(specs),'accounts',physical.P,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        pending={pool.submit(one,s):s for s in specs}
        for f in as_completed(pending):
            s=pending[f]
            try:r=f.result()
            except Exception as error:r=dict(id=s['id'],status='WORKER_FAILED_RETAINED',error=repr(error),spec=s)
            rows.append(r);counts=pd.Series([r['status'] for r in rows]).value_counts().to_dict()
            write_json(physical.P/f'{a.matrix}_status.json',dict(planned=len(specs),finished=len(rows),status_counts=counts,results=rows,
                holdout_accessed=False,plan_sha256=digest(physical.P/'experiment_plan.json')))
            print('Signed study',len(rows),'/',len(specs),counts,flush=True)
    verify_execution_inputs()
    if any(r['status']!='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in rows):
        raise RuntimeError('Review failed accounts; do not drop them or publish incomplete comparisons')


if __name__=='__main__':main()
