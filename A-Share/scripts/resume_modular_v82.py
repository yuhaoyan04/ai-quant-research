"""Resume ownership after metadata-only writer failure; never duplicate active numerical tasks."""
import json,os,subprocess,sys,time,fcntl
from pathlib import Path
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from recover_model_receipts_v82 import run_once,register
from train_modular_v82 import identifier
from run_modular_v82 import launch,wait
from build_factors_v82 import B,ROOT,save

def alive(pid,needle):
    p=Path(f"/proc/{pid}")
    try:
        state=(p/"stat").read_text().split(") ",1)[1].split()[0]
        cmd=(p/"cmdline").read_bytes()
        return state!="Z" and needle.encode() in cmd
    except FileNotFoundError:return False

def accepted(name):
    p=B/(name+"_acceptance.json")
    return p.exists() and json.loads(p.read_text())["status"]=="PASS"

def main():
    lock=(B/".resume_owner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    register()
    frozen=json.loads((B/"fit_plan.json").read_text())
    tree_tasks=[t for t in frozen["tasks"] if t["stage"]=="tree"]
    freeze_plan(B/"resume_schedule_plan.json",dict(source_sha256=sha256(__file__),original_tree_pid=3482869,
        original_linear_accounts_pid=3602931,adaptive_account_workers=12,tree_account_workers=20,model_audit_workers=8,
        reason="Preserve running numeric fits and linear accounts; recover only NaN-native-parameter receipts. Run disjoint account families concurrently.",
        original_candidates_unchanged=True,original_numeric_sources_unchanged=True,new_holdout_evaluation=False))
    adaptive=None;cached=None;tree_accounts=None;model_audit=None;last_recovery=0
    if not accepted("physical_adaptive"):
        adaptive=launch("replay_modular_v82.py",["adaptive","--workers","12"],"accounts_adaptive_resumed")
    else:print("Adaptive accounts already accepted",flush=True)
    while True:
        now=time.monotonic()
        if now-last_recovery>60:
            rr=run_once();last_recovery=now
            print("Receipt recovery",len(rr["pending_artifacts"]),"XGB artifacts pending",flush=True)
        tree_active=alive(3482869,"train_modular_v82.py")
        linear_active=alive(3602931,"replay_modular_v82.py")
        if not linear_active:
            require(accepted("physical_linear"),"Original linear account stage failed; retain all failures")
        if not tree_active and cached is None and not accepted("tree"):
            rr=run_once();require(not rr["pending_artifacts"],"Original tree pool ended with incomplete numerical artifacts")
            require(all((B/"fits"/identifier(t)/"receipt.json").exists() for t in tree_tasks),"Missing non-XGB receipt")
            cached=launch("train_metadata_safe_v82.py",["tree","--workers","20"],"tree_cached_acceptance")
        if cached is not None and cached.poll() is not None:
            wait(cached,"tree_cached_acceptance");cached=None
            require(accepted("tree"),"Cached full tree inventory not accepted")
        if accepted("tree") and model_audit is None and not accepted("audit_models"):
            model_audit=launch("audit_modular_v82.py",["models","--workers","8"],"audit_models")
        if accepted("tree") and tree_accounts is None and not accepted("physical_tree"):
            tree_accounts=launch("replay_modular_v82.py",["tree","--workers","20"],"accounts_tree_resumed")
        for process,name in [(adaptive,"accounts_adaptive_resumed"),(tree_accounts,"accounts_tree_resumed"),(model_audit,"audit_models")]:
            if process is not None and process.poll() is not None:
                require(process.returncode==0,"Retained failed resumed stage "+name+"; inspect log")
        fit_count=len(list((B/"fits").glob("*/receipt.json")))
        account_count=len(list((B/"physical/accounts").glob("*/physical_accounting_acceptance.json")))
        save(B/"resume_status.json",dict(fit_receipts=fit_count,planned_fits=850,account_audits=account_count,planned_accounts=630,
             original_tree_active=tree_active,original_linear_active=linear_active,model_audit_complete=accepted("audit_models"),
             physical_adaptive_complete=accepted("physical_adaptive"),physical_tree_complete=accepted("physical_tree"),
             updated_utc=time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime())))
        if all(accepted(n) for n in ["tree","physical_linear","physical_adaptive","physical_tree","audit_models"]):break
        time.sleep(20)
    wait(launch("audit_modular_v82.py",["accounts","--workers","12"],"audit_accounts"),"audit_accounts")
    print("All registered cases and independent audits complete; ready for analysis, attribution and publication.",flush=True)
if __name__=="__main__":main()
