"""Four preregistered accounts; data repairs are recorded, never parameter searches."""
import os
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import argparse,hashlib,json,multiprocessing,shutil,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.holdout_authorization import evaluation_scope
from fit_rich_factor_study import write_json

P=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/final_holdout_v66.yaml'


def planned_specs():
    cfg=yaml.safe_load(CONFIG.read_text());result=[]
    assert cfg['authorization']['model_selection_enabled'] is False
    for label in ['close5d','open5d']:
        for direction in ['long','long_short']:
            opts=cfg['long_recipe'] if direction=='long' else cfg['long_short_recipe']
            s=dict(id=f'{direction}_{label}',label=label,direction=direction,kind='frozen_final',
                signal='forest_rank',model='forest_rank',x='rank',y='median',cut='2025-01-01',start='2025-01-01',
                weights='minvar_turnover' if direction=='long' else 'hybrid_minvar',
                long_signal='forest_rank' if direction=='long' else 'defensive_lowbeta',
                names_total=opts['names_total'],retain_multiple=opts['retain_multiple'],resize_band=opts['resize_band'],
                borrow_fraction=.05,borrow_lag=1,borrow_rate=.08,capacity_enabled=True,short_pool='liquid',
                participation=.05,impact_coefficient=.5,opening_basis='official')
            if direction=='long':s['adv_floor_cny']=opts['adv_floor_cny']
            result.append(s)
    assert {s['id'] for s in result}==set(cfg['primary_accounts']+cfg['diagnostic_accounts'])
    return result


def make_snapshot():
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25')
    parent=ROOT/'data/processed/a_share_strategy_v65/snapshot_de80fee130f6317a/snapshot.json'
    impl=dict(json.loads(parent.read_text())['implementation_sha256'])
    for name in impl:assert digest(ROOT/name)==impl[name],name
    for pattern in ['scripts/*v66.py','src/quant_research/holdout_authorization.py','tests/test_final_holdout_v66.py','config/final_holdout*v66.yaml']:
        for p in ROOT.glob(pattern):
            if p.name in {'publish_final_holdout_v66.py','seal_final_holdout_v66.py','run_final_evaluation_v66.py'}:continue
            impl[str(p.relative_to(ROOT))]=digest(p)
    inputs={}
    # Include every actual input, not the superseded engineering epoch.
    for folder in ['final_evaluation','fits','daily_final','daily_r2','windows','borrow_market','sources','rights','entitlements_working']:
        for p in (P/folder).rglob('*'):
            if p.is_file():inputs[str(p.relative_to(ROOT))]=digest(p)
    for name in ['preregistration.json','preregistration_archive.json','source_extent.json','fit_plan.json','fit_acceptance.json',
                 'share_exchanges.json','merger_target_zero_allocations.json']:
        inputs[str((P/name).relative_to(ROOT))]=digest(P/name)
    for name in ['data/a_share_full/calendar.parquet','data/a_share_full/benchmark_indices.parquet',
                 'data/a_share_full/instrument_coverage.parquet']:
        inputs[name]=digest(ROOT/name)
    registry=P/'entitlements_working'
    files={n:registry/n for n in ['distributions_working.parquet','calendar_review_queue.csv','restructuring_reviews.parquet']}
    files['rights_working.parquet']=P/'rights/rights_working.parquet'
    files['share_exchanges.json']=P/'share_exchanges.json'
    files['closure_notices.csv']=P/'sources/notices/financial_closure_notices.csv'
    material=dict(implementation_sha256=impl,input_files=inputs,registry_files={n:digest(f) for n,f in files.items()},
        specs=planned_specs(),holdout_accessed=True,model_selection_enabled=False,
        parent_snapshot_sha256=digest(parent),authorization_sha256=digest(CONFIG),
        parent_delivery_sha256=digest(ROOT/'data/processed/a_share_strategy_v65/delivery_release.json'),
        physical_reference_separation='Unconfirmed reference retains factor/label segment break; raw accounting allowed only with independently complete same-EX allocation or explicit zero-allocation proof. Unresolved held record calendars block.',
        analysis_protocol=dict(sharpe_zero_rf_252=True,cagr_calendar_span=True,year_diagnostics=True,
            benchmark='CSI300 price return only; historical alpha OLS descriptive',
            bootstrap_block_sessions=20,bootstrap_replicates=1000,seed=42))
    key=hashlib.sha256(json.dumps(material,sort_keys=True).encode()).hexdigest()[:16]
    dest=P/f'snapshot_{key}';(dest/'inputs').mkdir(parents=True,exist_ok=True)
    for name,source in files.items():
        target=dest/'inputs'/name
        if not target.exists():shutil.copy2(source,target)
        assert digest(target)==digest(source)
    freeze_plan(dest/'snapshot.json',material)
    freeze_plan(dest/'experiment_plan.json',dict(specs=planned_specs(),snapshot_sha256=digest(dest/'snapshot.json'),
        failures_retained=True,no_selection_after_results=True,holdout_accessed=True))
    write_json(P/'active_snapshot.json',dict(path=str(dest),status='AUTHORIZED_FIXED_EVALUATION'))
    return dest


def one(spec):
    import replay_final_holdout_engine_v66 as engine
    from strategy_signals_v63 import DIAGNOSTICS
    from audit_final_holdout_v66 import audit
    try:
        DIAGNOSTICS.clear();r=engine.attempt(spec)
        if r['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT':
            folder=engine.P/'accounts'/spec['id'];receipt=json.loads((folder/'receipt.json').read_text())
            if 'portfolio_diagnostics.parquet' not in receipt['files']:
                pd.DataFrame(DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
                receipt['files']['portfolio_diagnostics.parquet']=digest(folder/'portfolio_diagnostics.parquet')
                write_json(folder/'receipt.json',receipt)
            a=audit(folder)
            r.update(accounting_audit=a,status='SIGNED_ACCOUNT_AND_FINANCING_AUDITED')
        return dict(id=spec['id'],**r)
    except Exception as err:
        return dict(id=spec['id'],spec=spec,status='FAILED_RETAINED_FOR_REVIEW',error=repr(err),
            traceback=traceback.format_exc(),holdout_accessed=True)


def verify(snapshot):
    s=json.loads((snapshot/'snapshot.json').read_text())
    for key in ['implementation_sha256','input_files']:
        for name,sha in s[key].items():assert digest(ROOT/name)==sha,name
    for name,sha in s['registry_files'].items():assert digest(snapshot/'inputs'/name)==sha,name


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if args.verify:
        snapshot=Path(json.loads((P/'active_snapshot.json').read_text())['path']);verify(snapshot);return
    snapshot=make_snapshot()
    from replay_final_holdout_v66 import setup
    from audit_final_holdout_v66 import load_market,load_raw_context
    setup(snapshot);load_market();load_raw_context()
    specs=planned_specs();rows=[]
    print('Four fixed reserved-period accounts; no further selection',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(one,s):s for s in specs}
        for f in as_completed(futures):
            r=f.result();rows.append(r)
            write_json(snapshot/'all_status.json',dict(planned=4,finished=len(rows),results=rows,holdout_accessed=True,
                no_parameters_changed_after_results=True,failures_dropped=False))
            print('Account status',r['id'],r['status'],r.get('error',''),flush=True)
    verify(snapshot)
    if any(r['status']!='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in rows):
        raise RuntimeError('All four accounts must pass; incomplete results cannot be sealed as performance')


if __name__=='__main__':main()
