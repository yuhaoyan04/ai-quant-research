"""Attach the current-version test decision and migrate active status, preserving legacy results."""

import argparse
import json
from pathlib import Path
from shutil import copy2

from index_build.data_release import final_test_decision
from index_build.sources import digest
from index_paths import INDEX,ENHANCEMENT
from bind_clean_inputs import checked_manifest
from build_clean_features import write


def finalize(root,source,output,activate=False):
    if output.exists():raise ValueError('Use a new immutable finalized directory')
    checked_manifest(source);output.mkdir(parents=True)
    for p in source.iterdir():
        if p.is_file() and p.name not in ['manifest.json','final_test_gate.json','summary.json']:copy2(p,output/p.name)
    data=json.loads((root/'release.json').read_text());orders=json.loads((root/'execution-audit/receipt.json').read_text())
    development=json.loads((source/'decision.json').read_text());decision=final_test_decision(data,development,orders)
    write(output/'final_test_gate.json',decision)
    summary=json.loads((source/'summary.json').read_text());summary['final_test_gate']=decision
    summary['source_evaluation_manifest_sha256']=digest(source/'manifest.json')
    write(output/'summary.json',summary)
    write(output/'manifest.json',dict(scope='public_native_development_results',holdout_accessed=False,
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    if activate:
        path=ENHANCEMENT/'config/research-stage.json';stage=json.loads(path.read_text())
        stage.setdefault('legacy_strategy_evidence_bundle',stage['evidence_bundle'])
        stage.setdefault('legacy_strategy_evidence_manifest_sha256',stage['evidence_manifest_sha256'])
        stage.update(state='NATIVE_DEVELOPMENT_PASSED_PENDING_FINAL_PROTOCOL' if development['development_gate_passed'] else 'DEVELOPMENT_ONLY',
            evidence_bundle=str(output.resolve().relative_to(INDEX)),evidence_manifest_sha256=digest(output/'manifest.json'),
            current_development_bundle=str(output.resolve().relative_to(INDEX)),
            current_development_manifest_sha256=digest(output/'manifest.json'),
            development_gate_passed=development['development_gate_passed'],passing_candidates=development['passing_candidates'],
            may_prepare_reserved_protocol=decision['may_prepare_final_test_protocol'],
            current_version_development_passed=development['development_gate_passed'],
            current_version_strategy_performance_evaluated=True,final_test_gate=decision)
        write(path,stage)
    print(json.dumps(decision))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--activate',action='store_true')
    a=p.parse_args();finalize(a.root,a.source,a.output,a.activate)
