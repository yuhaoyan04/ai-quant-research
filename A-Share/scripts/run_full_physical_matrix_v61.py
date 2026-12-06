"""Rerun all638 preregistered accounts using newly audited forecasts."""
import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
import hashlib
import json
import multiprocessing
import os
os.environ["PAIRED_RESEARCH_CONFIG"]="config/end_to_end_v60.yaml"
import pandas as pd
from replay_full_market_v61 import physical,setup,verify_execution_inputs,EVIDENCE
from audit_physical_replay_v61 import audit
from run_paired_replays_v55 import planned_specs
from quant_research.research_review import digest,freeze_plan
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.ingest import ROOT
from fit_rich_factor_study import write_json
import research_end_to_end_v51 as fits


FIT_EVIDENCE=ROOT/"data/processed/a_share_entitlements_v60"

def checked_forecast(row):
    folder=fits.P/"fits"/row["id"]
    assert digest(folder/"receipt.json")==row["receipt_sha256"]
    assert digest(folder/"prediction.npy")==row["prediction_sha256"]
    return row["id"],row["prediction_sha256"]


def one(spec):
    result=physical.attempt(spec)
    if result["status"]=="REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT":
        try:
            folder=physical.P/"accounts"/spec["id"]
            cached=folder/"physical_accounting_acceptance.json"
            previous=json.loads(cached.read_text()) if cached.exists() else {}
            if (previous.get("receipt_sha256")==digest(folder/"receipt.json")
                and previous.get("source_sha256")==digest(ROOT/"scripts/audit_physical_replay_v61.py")
                and previous.get("base_arithmetic_source_sha256")==digest(ROOT/"scripts/audit_physical_replay_v61.py")):
                result["accounting_audit"]=previous
            else:result["accounting_audit"]=audit(folder)
            result["status"]="ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE"
        except Exception as error:
            import traceback
            result=dict(spec=spec,status="INDEPENDENT_AUDIT_FAILED_NO_PERFORMANCE",error=repr(error),traceback=traceback.format_exc(),holdout_accessed=False)
    return dict(id=spec["id"],**result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=32);parser.add_argument("--matrix",choices=("core","all"),default="all");args=parser.parse_args()
    require_sealed_research_policy(fits.CFG)
    acceptance=json.loads((FIT_EVIDENCE/"fit_acceptance.json").read_text())
    assert acceptance["fits_checked"]==958 and not acceptance["holdout_outcomes_accessed"]
    f=pd.read_csv(FIT_EVIDENCE/"fit_acceptance.csv");assert f.passed.all()
    assert digest(FIT_EVIDENCE/"fit_acceptance.csv")==acceptance["acceptance_sha256"]
    with ThreadPoolExecutor(max_workers=8) as pool:forecasts=dict(pool.map(checked_forecast,f.to_dict("records")))
    specs=planned_specs()
    if args.matrix=="core":specs=[s for s in specs if s["group"]=="core"]
    assert len(specs)==(638 if args.matrix=="all" else 130)
    specs=[dict(s,id="matrix__"+s["id"]) for s in specs]
    setup();verify_execution_inputs()
    lock=(physical.P/".account_writer.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    plan=dict(matrix=args.matrix,specs=specs,forecasts=forecasts,snapshot_sha256=digest(physical.P/"snapshot.json"),
        source_sha256=digest(__file__),auditor_sha256=digest(ROOT/"scripts/audit_physical_replay_v61.py"),
        failed_accounts_excluded_from_leaderboards=False,primary_performance_accepted=False,holdout_accessed=False,
        execution_dependencies_sha256=digest(physical.P/"execution_input_dependencies.json"))
    design=json.loads((fits.P/"physical_design_plan.json").read_text())
    expected=[dict(s,id="matrix__"+s["id"]) for s in design["specs"]]
    assert specs==([s for s in expected if s["group"]=="core"] if args.matrix=="core" else expected)
    plan["preregistered_design_sha256"]=digest(fits.P/"physical_design_plan.json")
    key=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    freeze_plan(physical.P/f"{args.matrix}_matrix_plan_{key}.json",plan)
    print("Fresh physical matrix planned",len(specs),physical.P,flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        futures={pool.submit(one,s):s for s in specs}
        for future in as_completed(futures):
            spec=futures[future]
            try:results.append(future.result())
            except Exception as error:results.append(dict(id=spec["id"],spec=spec,status="REPLAY_INVARIANT_OR_RUNTIME_FAILED_NO_PERFORMANCE",error=repr(error)))
            counts=pd.Series([r["status"] for r in results]).value_counts().to_dict()
            write_json(physical.P/f"{args.matrix}_matrix_status.json",dict(planned=len(specs),finished=len(results),status_counts=counts,
                results=results,primary_performance_accepted=False,holdout_accessed=False,provisional=True))
            print("Physical matrix",len(results),"/",len(specs),counts,flush=True)
    verify_execution_inputs()


if __name__=="__main__":main()
