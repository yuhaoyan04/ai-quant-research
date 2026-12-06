"""Rerun the full380 and add120 predeclared fully invested long-risk accounts."""
import argparse,fcntl,json,multiprocessing,os,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json
from run_strategy_study_v62 import planned_specs as parent_specs,checked_forecasts
from replay_strategy_v63 import setup,physical,verify_execution_inputs
from audit_strategy_account_v63 import audit,load_raw_context
from strategy_signals_v63 import DIAGNOSTICS

CONFIG=ROOT/'config/strategy_optimization_v63.yaml'


def planned_specs():
    cfg=yaml.safe_load(CONFIG.read_text());assert not cfg['holdout_accessed'] and cfg['research_end_exclusive']=='2025-01-01'
    specs=parent_specs()
    for label in cfg['labels']:
        for cut in cfg['folds']:
            for signal in cfg['signals']:
                for weights in cfg['weights']:
                    specs.append(dict(id=f'long_risk__{label}__{signal}__{cut}__{weights}',kind='fold_safe_blend',
                        signal=signal,model=signal,group='long_risk',variant=weights,label=label,
                        cut=f'{cut}-01-01',start=f'{cut}-01-01',direction='long',x='rank',y='median',
                        names_total=200,retain_multiple=2,resize_band=.1,weights=weights,borrow_rate=.08,
                        short_pool='liquid',adv_floor_cny=5e7))
    assert len(specs)==500 and len({s['id'] for s in specs})==500
    return specs


def one(spec):
    try:
        DIAGNOSTICS.clear()
        folder=physical.P/'accounts'/spec['id']
        if (folder/'receipt.json').exists() and spec['weights']=='minvar_turnover' and not (folder/'portfolio_diagnostics.parquet').exists():
            archive=physical.P/'interrupted_accounts';archive.mkdir(exist_ok=True)
            folder.rename(archive/(spec['id']+'__'+digest(folder/'receipt.json')[:12]))
        result=physical.attempt(spec)
        if result['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT':
            receipt=json.loads((folder/'receipt.json').read_text())
            if 'portfolio_diagnostics.parquet' not in receipt['files']:
                pd.DataFrame(DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
                receipt['files']['portfolio_diagnostics.parquet']=digest(folder/'portfolio_diagnostics.parquet')
                receipt['contract_binding_sha256']=digest(ROOT/'scripts/replay_strategy_v63.py')
                write_json(folder/'receipt.json',receipt)
            existing=folder/'physical_accounting_acceptance.json'
            accepted=json.loads(existing.read_text()) if existing.exists() else {}
            if accepted.get('receipt_sha256')!=digest(folder/'receipt.json') or accepted.get('source_sha256')!=digest(ROOT/'scripts/audit_strategy_account_v63.py'):
                accepted=audit(folder)
            result['accounting_audit']=accepted;result['status']='SIGNED_ACCOUNT_AND_FINANCING_AUDITED'
        return dict(id=spec['id'],**result)
    except Exception as error:
        return dict(id=spec['id'],spec=spec,status='FAILED_RETAINED_FOR_REVIEW',error=repr(error),traceback=traceback.format_exc(),holdout_accessed=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=64);p.add_argument('--matrix',choices=('pilot','all'),default='all');a=p.parse_args()
    specs=planned_specs();forecasts=checked_forecasts();setup();verify_execution_inputs()
    plan=dict(specs=specs,forecasts=forecasts,config_sha256=digest(CONFIG),source_sha256=digest(__file__),
        snapshot_sha256=digest(physical.P/'snapshot.json'),dependencies_sha256=digest(physical.P/'execution_input_dependencies.json'),
        auditor_sha256=digest(ROOT/'scripts/audit_strategy_account_v63.py'),holdout_accessed=False,failed_accounts_dropped=False,
        previous380_design_unchanged=True,extra120_declared_before_outcomes=True,
        corporate_and_invoice_fixes_are_not_parameter_tuning=True)
    freeze_plan(physical.P/'experiment_plan.json',plan)
    if a.matrix=='pilot':
        specs=[s for s in specs if (s['group']=='main' and s['signal']=='trees_neutral' and s['direction']=='long_short' and s['cut'] in {'2020-01-01','2021-01-01'})
          or (s['group']=='long_risk' and s['signal']=='defensive_prior' and s['weights']=='minvar_turnover' and s['cut']=='2024-01-01')
          or (s['group']=='main' and s['signal']=='et' and s['direction']=='long' and s['label']=='close5d' and s['cut']=='2020-01-01')
          or (s['group']=='holding' and s['signal']=='forest_rank' and s['direction']=='long_short' and s['variant']=='proximal100' and s['label']=='close5d' and s['cut']=='2020-01-01')]
        assert len(specs)==8
    load_raw_context()
    lock=(physical.P/'.account_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[];print('Reconciled contract and long-risk study',len(specs),physical.P,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(one,s):s for s in specs}
        for future in as_completed(futures):
            spec=futures[future]
            try:r=future.result()
            except Exception as error:r=dict(id=spec['id'],status='WORKER_FAILED_RETAINED',error=repr(error),spec=spec)
            rows.append(r);counts=pd.Series([r['status'] for r in rows]).value_counts().to_dict()
            write_json(physical.P/f'{a.matrix}_status.json',dict(planned=len(specs),finished=len(rows),results=rows,status_counts=counts,
                plan_sha256=digest(physical.P/'experiment_plan.json'),holdout_accessed=False))
            print('Contract study',len(rows),'/',len(specs),counts,flush=True)
    verify_execution_inputs()
    if any(r['status']!='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in rows):raise RuntimeError('Review every failed account before publishing')


if __name__=='__main__':main()
