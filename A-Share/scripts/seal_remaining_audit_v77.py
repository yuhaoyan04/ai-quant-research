"""Seal the complete review graph; explicitly exclude an alpha/deployment claim."""
import argparse,json,shutil
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,source_migrations,verify_files,verify_release
from audit_remaining_v77 import B
from close_remaining_audit_v77 import GATES


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args();release=B/'delivery_release.json'
    if a.verify or release.exists():print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    for name in GATES:require(read(B/f'{name}_acceptance.json')['status'].startswith('PASS'),'Unaccepted audit '+name)
    reg=read(B/'resolution_register.json');require(reg['pending_executable_audit_tasks']==0 and reg['unverified_external_facts_remain'],'Resolution register hides missing evidence')
    tests=read(B/'test_acceptance.json');public=read(B/'public_test_acceptance.json');require(tests['failures']==public['failures']==0 and tests['passed']==public['passed'],'Test evidence incomplete')
    require(read(B/'publication_evidence.json')['frozen_performance_section_unchanged'],'Historical result section changed')
    moves=source_migrations(ROOT);expected={};cfg=yaml.safe_load((ROOT/'config/remaining_audit_v77.yaml').read_text());checks=read(B/'parent_integrity.json')
    for key in ['parent_delivery','account_manifest']:
        path=ROOT/cfg[key];require(sha256(path)==checks[key]['manifest_sha256'],'Parent changed since verification')
        for name,sha in read(path)['files'].items():expected[moves.get((name,sha),name)]=sha
        expected[str(path.relative_to(ROOT))]=sha256(path)
    expected.update({n:h for n,h in public['source_files'].items() if n!='config/current_research.yaml'})
    require(sha256(ROOT/'config/current_research.yaml')==public['source_files']['config/current_research.yaml'],'Current config changed after public export')
    expected.update(tests['test_files']);expected[tests['log_path']]=tests['log_sha256'];expected[public['log_path']]=public['log_sha256']
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=B/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        require(sha256(ROOT/name)==sha256(dest),'Publication changed while sealing');publication[name]=str(dest.relative_to(ROOT))
    for file in B.rglob('*'):
        if file.is_file() and not file.name.startswith('.') and file.name not in ['delivery_release.json','public_delivery_receipt.json']:expected[str(file.relative_to(ROOT))]=sha256(file)
    for name,sha in read(B/'increment_acceptance.json')['references'].items():expected[name]=sha
    checked=verify_files(ROOT,expected)
    record=dict(status='SEALED_RESEARCH_LOOP_AUDITS_WITH_UNVERIFIED_EXTERNAL_ASSUMPTIONS',files=expected,publication=publication,verification=checked,
        full_prediction_vectors=958,full_prediction_rows=960364638,research_accounts=1110,detailed_accounts=25,execution_fills=1846777,
        optimizer_nonfinite_guard_fixed=True,finite_optimizer_outputs_unchanged=True,diagnostic_linear_solves=10,new_selected_model_fits=0,new_strategy_backtests=0,new_holdout_evaluations=0,
        selected_strategy_changed=False,historical_result_section_changed=False,pending_executable_audit_tasks=0,external_facts_certified=False,incremental_alpha_proved=False,production_approved=False,source_sha256=sha256(__file__))
    with release.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print('Remaining research-loop review sealed',checked,flush=True)


if __name__=='__main__':main()
