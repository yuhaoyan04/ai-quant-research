"""Complete the unchanged experiment matrix after the share-exchange repair."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from quant_research.ingest import ROOT
from fit_rich_factor_study import write_json

P=ROOT/"data/processed/a_share_full_rebuild_v60"
ENV={**os.environ,"PAIRED_RESEARCH_CONFIG":"config/end_to_end_v60.yaml","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONPATH":"src:scripts"}


def command(script,*args):
    write_json(P/"progress.json",dict(stage=script,completed=False,holdout_accessed=False,updated_at=datetime.now(timezone.utc).isoformat()))
    with (ROOT/"run_logs"/(script.removesuffix('.py')+'.log')).open('a') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,args)],cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
    print("Completed",script,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=96);p.add_argument('--start',choices=('accounts','audit','analysis'),default='accounts');a=p.parse_args()
    base=ROOT/'data/processed/a_share_physical_replays_v61'
    if a.start=='accounts':command('run_full_physical_matrix_v61.py','--matrix','all','--workers',a.workers)
    snapshot=Path(json.loads((base/'active_snapshot.json').read_text())['path'])
    if a.start!='analysis':
        command('audit_full_matrix_v61.py',snapshot,'--matrix','all','--workers',8)
        command('audit_stale_inventories_v61.py',snapshot)
    command('analyze_full_matrix_v61.py',snapshot)
    write_json(P/'progress.json',dict(stage='COMPLETE_REBUILD_AND_ANALYSIS',completed=True,report_publication_pending=True,
        physical_version=61,holdout_accessed=False,completed_at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
