"""Finite30 paired long-risk cases; no new features, fits or sealed outcomes."""
import argparse,fcntl,json,multiprocessing,os,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json
from run_strategy_study_v62 import checked_forecasts
from replay_strategy_v65 import setup,physical,verify_execution_inputs
from audit_strategy_account_v65 import audit,load_market,load_raw_context

CONFIG=ROOT/'config/strategy_long_leg_v65.yaml'


def planned_specs():
    cfg=yaml.safe_load(CONFIG.read_text());assert not cfg['holdout_accessed']
    result=[]
    for label in cfg['labels']:
        for cut in cfg['folds']:
            for variant,opts in cfg['variants'].items():
                result.append(dict(id=f'long_leg__{label}__{cut}__{variant}',group='long_leg',variant=variant,
                    holding='proximal100',signal='forest_rank',model='forest_rank',kind='fold_safe_blend',label=label,
                    cut=f'{cut}-01-01',start=f'{cut}-01-01',direction='long_short',x='rank',y='median',
                    borrow_rate=.08,short_pool='liquid',borrow_fraction=.05,borrow_lag=1,capacity_enabled=True,
                    names_total=100,retain_multiple=3,resize_band=.2,**opts))
    assert len(result)==30
    return result


def one(spec):
    try:
        from strategy_signals_v63 import DIAGNOSTICS
        DIAGNOSTICS.clear()
        r=physical.attempt(spec)
        if r['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT':
            folder=physical.P/'accounts'/spec['id']
            receipt=json.loads((folder/'receipt.json').read_text())
            if 'portfolio_diagnostics.parquet' not in receipt['files']:
                pd.DataFrame(DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
                receipt['files']['portfolio_diagnostics.parquet']=digest(folder/'portfolio_diagnostics.parquet')
                write_json(folder/'receipt.json',receipt)
            existing=folder/'physical_accounting_acceptance.json'
            a=json.loads(existing.read_text()) if existing.exists() else {}
            if a.get('receipt_sha256')!=digest(folder/'receipt.json') or a.get('source_sha256')!=digest(ROOT/'scripts/audit_strategy_account_v65.py'):
                a=audit(folder)
            r.update(accounting_audit=a,status='SIGNED_ACCOUNT_AND_FINANCING_AUDITED')
        return dict(id=spec['id'],**r)
    except Exception as e:
        return dict(id=spec['id'],spec=spec,status='FAILED_RETAINED_FOR_REVIEW',error=repr(e),traceback=traceback.format_exc(),holdout_accessed=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=48);p.add_argument('--matrix',choices=('pilot','all'),default='all');a=p.parse_args()
    specs=planned_specs();forecasts=checked_forecasts();setup();deps=verify_execution_inputs()
    freeze_plan(physical.P/'experiment_plan.json',dict(specs=specs,forecasts=forecasts,source_sha256=digest(__file__),
        config_sha256=digest(CONFIG),snapshot_sha256=digest(physical.P/'snapshot.json'),
        dependencies_sha256=digest(physical.P/'execution_input_dependencies.json'),holdout_accessed=False,
        failed_accounts_dropped=False,broker_inventory_verified=False,finite_design_declared_before_outcomes=True))
    if a.matrix=='pilot':
        specs=[s for s in specs if s['cut']=='2024-01-01']
        assert len(specs)==6
    load_market();load_raw_context()
    lock=(physical.P/'.account_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[];print('Long-leg study',len(specs),physical.P,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(one,s):s for s in specs}
        for f in as_completed(futures):
            spec=futures[f]
            try:r=f.result()
            except Exception as e:r=dict(id=spec['id'],status='WORKER_FAILED_RETAINED',spec=spec,error=repr(e))
            rows.append(r);counts=pd.Series([r['status'] for r in rows]).value_counts().to_dict()
            write_json(physical.P/f'{a.matrix}_status.json',dict(planned=len(specs),finished=len(rows),results=rows,status_counts=counts,holdout_accessed=False,
                plan_sha256=digest(physical.P/'experiment_plan.json')))
            print('Long-leg',len(rows),'/',len(specs),counts,flush=True)
    verify_execution_inputs()
    if any(r['status']!='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in rows):raise RuntimeError('Review every failed account; never discard it')


if __name__=='__main__':main()
