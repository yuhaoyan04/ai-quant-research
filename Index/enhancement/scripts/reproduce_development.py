"""Replay the five recorded development phases into new directories; never open test outcomes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from index_paths import ENHANCEMENT,INDEX
from index_build.sources import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ENHANCEMENT/'data/csi1000-stability-inputs-v2')
    p.add_argument('--risk-audit',type=Path,default=ENHANCEMENT/'data/csi1000-targeted-risk-v1')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',action='store_true',help='Print argument arrays without reading stock panels or running experiments')
    a=p.parse_args();a.output=a.output.resolve();a.inputs=a.inputs.resolve();a.risk_audit=a.risk_audit.resolve()
    if a.output.exists():p.error('Use a new directory; previous experiments are immutable')
    calls=[];history=[ENHANCEMENT/'analysis/csi1000-targeted-iteration-v2',ENHANCEMENT/'analysis/csi1000-stability-evidence-v2']
    prior=history[-1];training=None

    def call(script,*args):calls.append([sys.executable,str(ENHANCEMENT/'scripts'/f'{script}.py'),*map(str,args)])

    def phase(label,spec,inputs):
        nonlocal prior
        study=a.output/f'{label}-study';diagnostics=a.output/f'{label}-diagnostics';evidence=a.output/f'{label}-evidence'
        call('study_targeted_iteration','--inputs',inputs,'--risk-audit',a.risk_audit,
             '--spec',ENHANCEMENT/'config'/f'{spec}-20261207.json','--output',study)
        call('diagnose_targeted_results','--inputs',inputs,'--study',study,'--risk-audit',a.risk_audit,'--output',diagnostics)
        args=['--study',study,'--diagnostics',diagnostics,'--inputs',inputs,'--prior-bundle',prior,'--output',evidence]
        if training is not None:args.extend(['--training-dataset',training])
        if label=='allocation':args.extend(['--history-bundle',*history])
        call('evaluate_stability',*args);prior=evidence;history.append(evidence)

    aligned=a.output/'aligned-inputs'
    call('prepare_signal_alignment','--inputs',a.inputs,'--output',aligned)
    phase('aligned','signal-alignment',aligned)
    prices=a.output/'price-inputs';call('prepare_price_sleeves','--inputs',aligned,'--output',prices)
    phase('prices','price-impact',prices)
    training=a.output/'verified-labels';models=a.output/'model-inputs'
    call('fit_open_aligned_models','--prepare','--output',training)
    call('fit_open_aligned_models','--dataset',training,'--inputs',prices,
         '--spec',ENHANCEMENT/'config/open-aligned-verified-20261207.json','--output',models)
    phase('models','open-aligned-verified',models)
    phase('joint','joint-projection',models)
    allocated=a.output/'allocation-inputs'
    call('prepare_risk_allocation','--inputs',models,'--verified-training',training,'--output',allocated)
    phase('allocation','risk-allocation',allocated)
    if a.plan:
        print(json.dumps(dict(holdout_accessed=False,commands=calls),indent=2));return
    manifest=json.loads((a.inputs/'manifest.json').read_text())
    if manifest['holdout_accessed'] or manifest['last']>'2024-12-31':raise ValueError('Development input boundary required')
    a.output.mkdir(parents=True)
    (a.output/'run_plan.json').write_text(json.dumps(dict(holdout_accessed=False,
        source_manifest_sha256=digest(a.inputs/'manifest.json'),commands=calls),indent=2)+'\n')
    for argv in calls:subprocess.run(argv,cwd=INDEX,check=True)
    print(f'Development replay completed: {prior}; reserved test outcomes remain sealed')


if __name__=='__main__':main()
