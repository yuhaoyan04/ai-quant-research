"""Print or execute the full data-only history repair graph in fresh directories."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from index_paths import INDEX,ENHANCEMENT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',action='store_true')
    a=p.parse_args();root=a.output.resolve()
    if root.exists():raise ValueError('Use a new output root')
    audit=root/'audit';evidence=root/'evidence';candidate=root/'candidate';proofs=root/'rights_proofs';primary=root/'primary_levels'
    calls=[]
    def call(script,*args):calls.append([sys.executable,str(ENHANCEMENT/'scripts'/f'{script}.py'),*map(str,args)])
    call('audit_native_foundation','--output',audit/'native_foundation')
    call('collect_full_history_evidence','--output',evidence)
    call('audit_full_history','--evidence',evidence,'--output',audit/'row_audit-v4')
    call('collect_rights_result_proofs','--evidence',evidence,'--audit',audit/'row_audit-v4','--output',proofs)
    call('merge_history_repairs','--source',audit/'row_audit-v4','--additional',proofs,'--output',audit/'row_audit-v6')
    call('collect_rights_result_proofs','--evidence',evidence,'--audit',audit/'row_audit-v6','--output',root/'rights_proofs_extended','--lookback-days',20)
    call('merge_history_repairs','--source',audit/'row_audit-v6','--additional',root/'rights_proofs_extended','--output',audit/'row_audit-v7')
    call('collect_remaining_history_notices','--audit',audit/'row_audit-v7','--output',root/'issuer_status_notices')
    call('audit_history_status_proofs','--source',root/'issuer_status_notices','--rows',audit/'row_audit-v7','--output',root/'status_proofs')
    call('build_full_history_candidate','--audit',audit/'row_audit-v7','--status-proofs',root/'status_proofs','--output',candidate)
    call('check_full_history_candidate','--root',candidate,'--output',audit/'independent_candidate-v3')
    call('audit_reserved_file_metadata','--output',audit/'reserved_metadata')
    call('audit_reserved_keys','--output',audit/'reserved_key_metadata-v3')
    call('catalog_primary_references','--audit',audit/'row_audit-v7','--output',primary)
    call('finalize_full_history_audit','--root',audit,'--row-name','row_audit-v7','--independent-name','independent_candidate-v3',
         '--candidate',candidate,'--primary',primary,'--output',root/'public_evidence')
    plan=dict(scope='data_only',new_model_fits=0,new_backtests=0,reserved_strategy_tests=0,commands=calls)
    if a.plan:print(json.dumps(plan,indent=2));return
    root.mkdir(parents=True);(root/'run_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    for argv in calls:subprocess.run(argv,cwd=INDEX,check=True)
    print('Data proof written. Open reference/status/calendar evidence gaps still prevent complete-history sealing.')


if __name__=='__main__':main()
