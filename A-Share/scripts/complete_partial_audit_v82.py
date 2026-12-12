"""Reuse completed certificates and increase audit concurrency; no strategy/model changes."""
import argparse,json,os,signal,time,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from build_factors_v82 import B,save
import audit_modular_v82 as audit
from train_modular_v82 import identifier
from defer_owner_for_audit_v82 import alive

def main(owner,previous,guard,workers):
    require(alive(owner,"resume_modular_v82.py") and alive(previous,"audit_modular_v82.py") and
            alive(guard,"defer_owner_for_audit_v82.py"),"Scheduling PIDs do not identify expected processes")
    inventory=json.loads((B/"partial_model_audit_inventory.json").read_text());jobs=inventory["tasks"]
    require(inventory["source_sha256"]==sha256(audit.__file__),"Frozen auditor changed")
    children=[int(n) for n in Path(f"/proc/{previous}/task/{previous}/children").read_text().split()]
    freeze_plan(B/"parallel_audit_schedule_amendment.json",dict(source_sha256=sha256(__file__),owner_pid=owner,
        previous_partial_pid=previous,previous_worker_pids=children,previous_guard_pid=guard,workers=workers,
        auditor_sha256=sha256(audit.__file__),inventory_sha256=sha256(B/"partial_model_audit_inventory.json"),
        reason="Linear replay completed; use its freed CPUs. Retain successful certificates, stop only old audit workers/scheduler guard, resume identical frozen audit inventory.",
        no_model_or_strategy_retraining=True,holdout_accessed=False))
    # The owner is already stopped. Stop its old resume guard before retiring
    # that auditor, so it cannot launch a second writer during this handover.
    os.kill(guard,signal.SIGTERM)
    os.kill(previous,signal.SIGTERM)
    for pid in children:
        if alive(pid,"audit_modular_v82.py"):os.kill(pid,signal.SIGTERM)
    while alive(previous,"audit_modular_v82.py") or any(alive(pid,"audit_modular_v82.py") for pid in children):time.sleep(.2)
    archived=B/"engineering_attempts/partial_audit_repartition";archived.mkdir(parents=True,exist_ok=True)
    cached={}
    for t in jobs:
        p=B/"fit_audit"/(identifier(t)+".json")
        if not p.exists():continue
        try:r=json.loads(p.read_text())
        except json.JSONDecodeError:
            p.rename(archived/p.name);continue
        if r.get("source_sha256")==sha256(audit.__file__) and r["task"]==t and r["status"]=="PASS":
            require(r["receipt_sha256"]==sha256(B/"fits"/identifier(t)/"receipt.json"),"Partial certificate input changed")
            cached[str(p.relative_to(B))]=sha256(p);audit.CACHED_FITS[identifier(t)]=r
    freeze_plan(B/"retained_partial_audit_certificates.json",dict(files=cached,source_sha256=sha256(audit.__file__)))
    print("Retained",len(cached),"certificates; continuing",len(jobs),"registered audits with",workers,"workers",flush=True)
    try:
        audit.context();audit.model_contracts()
        rows=[]
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for f in as_completed([pool.submit(audit.fit_one,t) for t in jobs]):
                rows.append(f.result())
                if len(rows)%40==0:print("Audited models",len(rows),"/",len(jobs),flush=True)
        freeze_plan(B/"partial_model_audit_acceptance.json",dict(status="PARTIAL_AUDIT_COMPLETE",checked=len(rows),
            files={str(Path("fit_audit")/(identifier(r["task"])+".json")):sha256(B/"fit_audit"/(identifier(r["task"])+".json")) for r in rows},
            holdout_accessed=False,source_sha256=sha256(audit.__file__)))
    finally:
        if alive(owner,"resume_modular_v82.py"):os.kill(owner,signal.SIGCONT)
        save(B/"parallel_audit_schedule_completed.json",dict(owner_resumed=True,partial_audit_accepted=(B/"partial_model_audit_acceptance.json").exists()))
    print("Partial audit complete; original owner resumed",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("owner",type=int);p.add_argument("previous",type=int);p.add_argument("guard",type=int)
    p.add_argument("--workers",type=int,default=24);a=p.parse_args();main(a.owner,a.previous,a.guard,a.workers)
