"""Rebuild and audit the recorded native development data graph into fresh directories."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from index_paths import INDEX,ENHANCEMENT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',action='store_true');a=p.parse_args();root=a.output.resolve()
    if root.exists():p.error('Use a new output root; original snapshots are immutable')
    calls=[]
    def call(script,*args):calls.append([sys.executable,str(ENHANCEMENT/'scripts'/f'{script}.py'),*map(str,args)])
    call('build_clean_features','--output',root/'features')
    call('build_clean_risk','--output',root/'risk-v2')
    call('build_clean_benchmark','--output',root/'benchmark-v3')
    call('bind_clean_inputs','--root',root,'--output',root/'portfolio-inputs')
    call('check_clean_data','--root',root,'--public-output',root/'static-evidence','--seal')
    for label in ['open','close']:
        call('fit_open_aligned_models','--dataset',root/'features','--inputs',root/'portfolio-inputs',
             '--spec',ENHANCEMENT/'config/native-execution-data-audit-20261208.json',
             '--target',label,'--output',root/f'{label}-models-v2')
    call('audit_clean_execution_data','--root',root,'--output',root/'execution-audit')
    # Examples are derived from availability flags, never from performance or later returns.
    call('export_execution_input_blocks','--inputs',root/'portfolio-inputs','--output',root/'execution_input_block_examples.csv')
    call('finalize_clean_data','--root',root,'--static-evidence',root/'static-evidence','--output',root/'public-evidence')
    if a.plan:print(json.dumps(dict(holdout_accessed=False,commands=calls),indent=2));return
    root.mkdir(parents=True)
    (root/'run_plan.json').write_text(json.dumps(dict(holdout_accessed=False,commands=calls),indent=2)+'\n')
    for argv in calls:subprocess.run(argv,cwd=INDEX,check=True)
    print(f'Data-only evidence: {root / "public-evidence"}; test-period strategy outcomes remain sealed')


if __name__=='__main__':main()
