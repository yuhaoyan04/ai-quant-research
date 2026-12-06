"""Full repair-to-results run, checkpointed at immutable stage receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
import subprocess
import sys
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json

P=ROOT/"data/processed/a_share_full_rebuild_v60"
DATA=ROOT/"data/processed/a_share_audited_research_v60"
FITS=ROOT/"data/processed/a_share_end_to_end_v60"
ENV={**os.environ,"PAIRED_RESEARCH_CONFIG":"config/end_to_end_v60.yaml","AUDITED_RESEARCH_CONFIG":"config/data_repair_v60.yaml",
    "AUDITED_RESEARCH_ROOT":"data/processed/a_share_audited_research_v60","OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4","PYTHONPATH":"src:scripts"}


def command(script,*args):
    stage=script.removesuffix(".py")
    print("Starting full rebuild stage",stage,flush=True)
    with (ROOT/"run_logs"/f"{stage}.log").open("a") as log:
        subprocess.run([sys.executable,str(ROOT/"scripts"/script),*args],cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_json(P/f"{stage}.done.json",dict(stage=stage,completed_at=datetime.now(timezone.utc).isoformat(),holdout_accessed=False))
    print("Completed full rebuild stage",stage,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--start",choices=("data","study","models","accounts","analysis"),default="data");args=parser.parse_args()
    require_sealed_research_policy({});P.mkdir(parents=True,exist_ok=True)
    stages=["data","study","models","accounts","analysis"];stages=stages[stages.index(args.start):]
    for stage in stages:
        write_json(P/"progress.json",dict(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),holdout_accessed=False,completed=False))
        if stage=="data":
            if not (DATA/"release.json").exists():command("build_full_research_v60.py","all")
        elif stage=="study":command("prepare_full_study_v60.py")
        elif stage=="models":
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(command,s) for s in ("run_all_fits_v55.py","materialize_training_table_v51.py")]
                for f in futures:f.result()
            command("audit_fits_v60.py")
        elif stage=="accounts":command("run_full_physical_matrix_v60.py","--matrix","all","--workers","32")
        elif stage=="analysis":
            base=ROOT/"data/processed/a_share_physical_replays_v60"
            snapshot=json.loads((base/"active_snapshot.json").read_text())["path"]
            command("audit_full_matrix_v60.py",snapshot,"--matrix","all","--workers","8")
            command("audit_stale_inventories_v60.py",snapshot)
            command("analyze_full_matrix_v60.py",snapshot)
    write_json(P/"progress.json",dict(stage="COMPLETE_REBUILD_AND_ANALYSIS",completed=True,holdout_accessed=False,
        completed_at=datetime.now(timezone.utc).isoformat(),report_publication_pending=True))


if __name__=="__main__":main()
