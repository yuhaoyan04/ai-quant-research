"""After every registered audit, analyze and publish; stop before final sealing/review."""
import json,time
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from build_factors_v82 import B,save
from defer_owner_for_audit_v82 import alive
from run_modular_v82 import launch,wait

STAGES=[("analyze_modular_v82.py","analysis","analysis"),
    ("select_strict_medians_v82.py","selection_consistency","selection_clarification"),
    ("resolve_protocols_v82.py","effective_protocols","protocol_resolution"),
    ("attribute_performance_v82.py","attribution","attribution"),
    ("stress_execution_v82.py","execution_stress","execution_stress"),
    ("publish_modular_v82.py","publication","publication")]

def accepted(name):
    try:return json.loads((B/(name+"_acceptance.json")).read_text())["status"]=="PASS"
    except (FileNotFoundError,json.JSONDecodeError):return False

def main():
    freeze_plan(B/"post_analysis_schedule_plan.json",dict(source_sha256=sha256(__file__),stages=STAGES,
        owner_pid=3681555,scope="Wait for all850 model and630 account independent audits; unchanged selection, attribution, fixed stress, publication only. No sealing or holdout evaluation."))
    while not (accepted("audit_models") and accepted("audit_accounts")):
        require(alive(3681555,"resume_modular_v82.py"),"Original owner stopped before all independent audits; retain failure and repair")
        time.sleep(20)
    for entry,name,receipt in STAGES:
        if accepted(receipt):print("Reuse accepted",name,flush=True);continue
        print("Starting",name,flush=True);wait(launch(entry,[],name),name)
    save(B/"analysis_pipeline_completed.json",dict(status="READY_FOR_VISUAL_REVIEW_PUBLIC_EXPORT_AND_SEAL",holdout_accessed=False))
    print("All registered analyses and publication ready; inspect figures, export/test source, then seal.",flush=True)

if __name__=="__main__":main()
