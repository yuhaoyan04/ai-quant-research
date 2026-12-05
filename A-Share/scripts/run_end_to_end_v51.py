"""Current paired research entry; public clones require the local raw parents.

No operation evaluates 2025-2026 strategy outcomes. Immutable releases are
verified and reused; no data, forecasts or ledgers are sent to any service.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from quant_research.ingest import ROOT
from quant_research.research_review import digest

P=ROOT/"data/processed/a_share_end_to_end_v51"
DATA=ROOT/"data/processed/a_share_audited_research_v49"
ENV={**os.environ,"PYTHONPATH":"src:scripts","OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4"}


def command(script,*args):
    subprocess.run([sys.executable,str(ROOT/"scripts"/script),*args],cwd=ROOT,env=ENV,check=True)


def verify_release():
    release=json.loads((P/"data_release.json").read_text())
    assert release["status"]=="FROZEN_FOR_RESEARCH" and not release["holdout_accessed"]
    assert digest(DATA/"release.json")==release["parent_release_sha256"]
    parent=json.loads((DATA/"release.json").read_text())
    jobs=[(P/n,sha) for n,sha in release["files"].items()]+[(ROOT/n,sha) for n,sha in parent["files"].items()]
    if (P/"training_table_release.json").exists():
        complete=json.loads((P/"training_table_release.json").read_text())
        assert complete["parent_release_sha256"]==digest(P/"data_release.json")
        jobs.extend((P/n,sha) for n,sha in complete["files"].items())
    def check(item):
        p,sha=item
        assert digest(p)==sha,p
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(check,jobs))


def run(stage):
    if (P/"research_release.json").exists() and stage in {"data","models","replay","audit","all"}:
        from freeze_end_to_end_v51 import verify
        verify_release()
        verify()
        print("Frozen research data, fits and accounts verified; create a new version for changed settings",flush=True)
        return
    if stage in {"data","all"}:
        if (P/"data_release.json").exists():
            verify_release()
        else:
            for script,args in [("audit_final_data_v51.py",[]),("extract_open_windows_v51.py",[]),("research_end_to_end_v51.py",["prepare"]),("research_end_to_end_v51.py",["statistics"]),("seal_dataset_v51.py",[])]:
                command(script,*args)
        if not (P/"training_table_release.json").exists():
            command("materialize_training_table_v51.py")
    if stage in {"models","all"}:
        verify_release()
        commands=[("research_end_to_end_v51.py",["core","--workers","16"]),("research_end_to_end_v51.py",["adaptive","--workers","16"]),("sensitivity_end_to_end_v51.py",[])]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(command,s,*a) for s,a in commands]
            for f in futures:
                f.result()
    if stage in {"replay","all"}:
        command("run_paired_replays_v51.py")
    if stage in {"audit","all"}:
        command("audit_end_to_end_v51.py")
        command("attribute_stock_pnl_v51.py")
        command("freeze_end_to_end_v51.py")
    if stage in {"report","all"}:
        command("publish_end_to_end_v51.py")
        modules=os.environ.get("QUANT_REPORT_NODE_MODULES","/tmp/quant-report-math/node_modules")
        subprocess.run(["node",str(ROOT/"scripts/render_report_html.js"),modules],cwd=ROOT,check=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=["data","models","replay","audit","report","all"])
    run(a.parse_args().stage)
