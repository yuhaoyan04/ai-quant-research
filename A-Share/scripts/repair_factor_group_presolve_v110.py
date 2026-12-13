"""Repair every failed V107 case by exact variable reparameterization only."""
from __future__ import annotations
import argparse,json,multiprocessing,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.dated_cost_presolve_v110 import solve
from audit_dated_objectives_v103 import _lp_stationarity
from build_factors_v82 import save
import run_factor_group_execution_v107 as run

B=run.B/'numerical_repair_v110'


def conditioned(*args,**kwargs):
    try:return solve(*args,**kwargs,certificate=_lp_stationarity)
    except Exception:
        spec=run.dated.logic.SPEC;folder=B/'unresolved_inputs'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
        names=['alpha','beta','cov','previous','buy_cost','sell_cost']
        arrays=dict(zip(names,args));arrays.update({k:v for k,v in kwargs.items() if v is not None})
        np.savez(folder/'input.npz',**arrays)
        raise


def writer(path,value):
    if path.name=='receipt.json':
        value['presolved_numerical_protocol_sha256']=sha256(B/'plan.json')
        value['presolved_solver_sha256']=sha256(ROOT/'src/quant_research/dated_cost_presolve_v110.py')
    run.write_trace(path,value)


def one(spec):
    run.native_solve=conditioned;run.scaled_solve=conditioned
    try:return run.one_attempt(spec)
    except Exception as exc:
        save(B/'failures'/f'{spec["id"]}.json',dict(spec=spec,error=repr(exc),traceback=traceback.format_exc()))
        raise


def main(workers):
    require(__debug__,'Physical simulation requires assertions')
    acceptance=json.loads((run.STAGE/'acceptance_groups.json').read_text())
    require(acceptance['status']=='REQUIRES_REVIEW' and acceptance['failures'],'No retained failures to repair')
    failed={r['id'] for r in acceptance['failures']}
    jobs=[dict(s,id=s['id']+'__presolved110',original_failed_id=s['id'],numerical_solver='presolved110')
          for s in run.specifications() if s['id'] in failed]
    require(len(jobs)==len(failed),'Incomplete failed-case mapping')
    B.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'src/quant_research/dated_cost_presolve_v110.py',
        ROOT/'scripts/run_factor_group_execution_v107.py',ROOT/'scripts/audit_dated_objectives_v103.py',
        run.B/'plan.json',run.STAGE/'acceptance_groups.json',run.B/'numerical_repair_v108/acceptance.json',run.B/'numerical_repair_v108/plan.json']
    freeze_plan(B/'plan.json',dict(specs=jobs,files={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        repair_all_failed_cases=True,change='Exact minimum-beta-budget affine coordinates; nonnegative excess-beta row; per-coordinate L1/power scale',
        unchanged='Scores, economic objective, stock/beta constraints, cash, execution, fees, impact and certificate threshold',
        certificate='Independent KKT LP of original dense covariance objective in original weight units, epsilon<=2e-7',
        raw_conic_certificate_not_substituted_with_zero=True,numerical_objective_scales=[1000,100000,10000000],
        economics_or_outcome_search=False,independent_test=False))
    run.prepare();run.initialize();run.dated.logic.physical.write_json=writer
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        pending={pool.submit(one,s):s for s in jobs}
        for future in as_completed(pending):
            spec=pending[future]
            try:
                row=future.result();rows.append(row)
                print('PRESOLVED ACCOUNT AUDITED',len(rows),'/',len(jobs),spec['label'],spec['comparison_group'],row['sharpe'],flush=True)
            except Exception as exc:failures.append(dict(id=spec['id'],error=repr(exc)));print('RETAINED PRESOLVED FAILURE',failures[-1],flush=True)
            save(B/'progress.json',dict(rows=rows,failures=failures,planned=len(jobs)))
    pd.DataFrame(rows).to_csv(B/'metrics.csv',index=False)
    save(B/'acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures,planned=len(jobs),
        economic_settings_unchanged=True,all_original_attempts_retained=True))
    require(not failures,'Retain unresolved cases; never publish partial portfolios')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);args=p.parse_args();main(args.workers)
