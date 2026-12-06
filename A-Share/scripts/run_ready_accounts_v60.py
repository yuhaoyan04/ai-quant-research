"""Overlap audited ready forecasts with unchanged, preregistered account cases.

A single writer lock prevents simultaneous attempts of the same account.
The final full-matrix runner will verify/reuse these exact same receipts.
"""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import fcntl
import json
import multiprocessing
import os
import time
os.environ["PAIRED_RESEARCH_CONFIG"]="config/end_to_end_v60.yaml"

import pandas as pd
from replay_full_market_v60 import setup,verify_execution_inputs,physical,BASE
from run_full_physical_matrix_v60 import one
from run_paired_replays_v55 import planned_specs
from audit_fits_v60 import check
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
import research_end_to_end_v51 as fits


def dependencies(spec):
    if spec["kind"]=="fit":return {spec["fit_id"]}
    ids=set()
    for day in pd.date_range(spec["start"],"2024-12-01",freq=f"{spec['months']}MS"):
        start=pd.Timestamp("2010-01-01") if spec["regime"]=="expanding" else day-pd.DateOffset(years=5 if spec["regime"]=="rolling5" else 8)
        span=6 if day.month in (1,7) else 3 if day.month in (4,10) else 1
        end=min(day+pd.DateOffset(months=span),pd.Timestamp("2025-01-01"))
        ids.add(fits.task_id((spec["label"],spec["model"],"rank","median",str(start.date()),str(day.date()),str(end.date()),"adaptive")))
    return ids


def main():
    setup();verify_execution_inputs()
    lock=(physical.P/".account_writer.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    design=json.loads((fits.P/"physical_design_plan.json").read_text())
    assert design["specs"]==planned_specs()
    specs=[dict(s,id="matrix__"+s["id"]) for s in design["specs"]]
    required={s["id"]:dependencies(s) for s in specs}
    validated={};submitted=set();results=[]
    fits.context()
    workers=int(os.environ.get("A_SHARE_ACCOUNT_WORKERS","96"))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool, ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("fork")) as audits:
        running={}
        while len(results)<len(specs):
            available={p.parent.name:p for p in (fits.P/"fits").glob("*/receipt.json")}
            wanted=set().union(*(required[s["id"]] for s in specs if s["id"] not in submitted))
            paths=[available[name] for name in sorted(wanted&available.keys()-validated.keys())
                   if time.time()-available[name].stat().st_mtime>=2]
            for result in audits.map(check,paths):
                validated[result["id"]]=result
            for spec in specs:
                if spec["id"] not in submitted and required[spec["id"]].issubset(validated):
                    running[pool.submit(one,spec)]=spec;submitted.add(spec["id"])
            if running:
                done,_=wait(running,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    spec=running.pop(future)
                    try:results.append(future.result())
                    except Exception as error:results.append(dict(id=spec["id"],spec=spec,status="REPLAY_INVARIANT_OR_RUNTIME_FAILED_NO_PERFORMANCE",error=repr(error)))
                    print("Ready physical accounts",len(results),"/",len(specs),flush=True)
            else:time.sleep(10)
            write_json(physical.P/"ready_matrix_status.json",dict(planned=len(specs),submitted=len(submitted),finished=len(results),
                results=results,audited_forecasts=len(validated),holdout_accessed=False,
                design_sha256=digest(fits.P/"physical_design_plan.json"),source_sha256=digest(__file__),workers=workers))
    print("Ready-account overlap complete; final full-matrix verification still required",flush=True)


if __name__=="__main__":main()
