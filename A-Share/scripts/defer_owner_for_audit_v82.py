"""Prevent a partial/full audit writer race; numerical workers keep running."""
import argparse,os,signal,time
from pathlib import Path
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from build_factors_v82 import B,save

def alive(pid,needle):
    try:
        p=Path(f"/proc/{pid}")
        return (p/"stat").read_text().split(") ",1)[1][0]!="Z" and needle.encode() in (p/"cmdline").read_bytes()
    except FileNotFoundError:return False

def main(owner,auditor):
    require(alive(owner,"resume_modular_v82.py") and alive(auditor,"audit_modular_v82.py"),"Scheduling PIDs do not identify expected owners")
    freeze_plan(B/"partial_audit_schedule_amendment.json",dict(source_sha256=sha256(__file__),owner_pid=owner,auditor_pid=auditor,
        change="Suspend scheduler only until partial model audit ends, then resume. Prevent simultaneous partial/full audit outputs; preserve all numerical children.",
        parameters_candidates_data_unchanged=True,holdout_accessed=False))
    os.kill(owner,signal.SIGSTOP)
    try:
        while alive(auditor,"audit_modular_v82.py"):time.sleep(10)
    finally:
        if alive(owner,"resume_modular_v82.py"):os.kill(owner,signal.SIGCONT)
        save(B/"partial_audit_schedule_completed.json",dict(owner_resumed=True,partial_audit_accepted=(B/"partial_model_audit_acceptance.json").exists()))
    print("Owner resumed after partial audit",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("owner",type=int);p.add_argument("auditor",type=int)
    a=p.parse_args();main(a.owner,a.auditor)
