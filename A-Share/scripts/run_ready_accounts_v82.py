"""Replay ready tree accounts while the final fits continue; no duplicate writers."""
import argparse,json,os,signal,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.research_recipe_v82 import resolve
from train_modular_v82 import identifier
from defer_owner_for_audit_v82 import alive
from build_factors_v82 import B,ROOT,save
import replay_modular_v82 as replay

def main(owner,workers):
    require(alive(owner,"resume_modular_v82.py"),"Expected resume owner missing")
    # All final fits are not yet accepted, so the original owner cannot already
    # be in this family. Stop its scheduler while this subset owns the writers.
    require(not (B/"tree_acceptance.json").exists(),"Use the full accepted-tree phase instead")
    os.kill(owner,signal.SIGSTOP)
    try:
        active=B/"process_accounts_tree_resumed.json"
        require(not active.exists() or not alive(json.loads(active.read_text())["pid"],"replay_modular_v82.py"),"Full tree replay already active")
        specs=[]
        for s in json.loads((B/"physical_plan.json").read_text())["specs"]:
            if not (s.get("families") or s.get("family") in ["xgb","gbdt","catboost"]):continue
            r=resolve(s)
            tasks=[dict(label=s["label"],cut=int(s["cut"][:4]),pool=r["factor_pool"],model=m,x=r["fit_task_input"],y=r["target"],stage="tree") for m in r["model_families"]]
            if all((B/"fits"/identifier(t)/"receipt.json").exists() for t in tasks):specs.append(s)
        require(0<len(specs)<80,"Expected a proper nonempty ready subset of the registered 80 tree accounts")
        freeze_plan(B/"ready_accounts_schedule_plan.json",dict(source_sha256=sha256(__file__),owner_pid=owner,workers=workers,specs=specs,
            replay_source_sha256=sha256(ROOT/"scripts/replay_modular_v82.py"),
            reason="Run complete registered cases while last independent fits continue. Suspend only the scheduler, then resume full80 phase, which reuses these exact completed accounts.",
            parameters_candidates_data_unchanged=True,holdout_accessed=False))
        replay.setup();rows=[]
        print("Ready account subset",len(specs),"/80",flush=True)
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for f in as_completed([pool.submit(replay.one,s) for s in specs]):
                r=f.result();rows.append(r)
                save(B/"ready_accounts_progress.json",dict(completed=len(rows),planned=len(specs),rows=rows))
                print("Ready account",r["id"],r["status"],flush=True)
        require(all(r["status"]=="AUDITED" for r in rows),"Ready-account failures retained")
        freeze_plan(B/"ready_accounts_acceptance.json",dict(status="PARTIAL_PHASE_COMPLETE",checked=len(rows),rows=rows,source_sha256=sha256(__file__)))
    finally:
        if alive(owner,"resume_modular_v82.py"):os.kill(owner,signal.SIGCONT)
    print("Ready accounts complete; original owner resumed",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("owner",type=int);p.add_argument("--workers",type=int,default=20)
    a=p.parse_args();main(a.owner,a.workers)
