"""Seal the complete long-only comparison and preserve v66/v67 evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan

BASE=ROOT/'data/processed/a_share_long_only_v68'
PARENT=ROOT/'data/processed/a_share_posthoc_attribution_v67/delivery_release.json'


def read(path): return json.loads(Path(path).read_text())


def verify():
    release=read(BASE/'delivery_release.json')
    def check(item):
        name, sha=item
        assert digest(ROOT/name)==sha, name
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(check, release['files'].items()))
    current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    if current.get('delivery_release')==str((BASE/'delivery_release.json').relative_to(ROOT)):
        for live, archive in release['publication'].items(): assert digest(ROOT/live)==digest(ROOT/archive),live
    print('Verified 50 audited research-only long accounts; frozen evaluation unchanged',flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--verify',action='store_true'); args=ap.parse_args()
    if args.verify or (BASE/'delivery_release.json').exists(): verify(); return
    snapshot=Path(read(BASE/'active_snapshot.json')['path'])
    accepted=read(snapshot/'analysis/acceptance.json')
    assert accepted['accounts']==50 and accepted['all_audited'] and accepted['all_long_only']
    assert accepted['max_control_nav_error']<1e-8 and len(accepted['exact_control_checks'])==10
    assert not accepted['holdout_accessed'] and accepted['new_fits']==0
    for name,sha in accepted['files'].items(): assert digest(snapshot/'analysis'/name)==sha,name
    render=read(BASE/'render_validation.json'); pub=read(BASE/'publication_evidence.json')
    assert render['source_sha256']==pub['report_sha256']==digest(ROOT/'PROJECT.md')
    assert render['html_sha256']==digest(ROOT/'docs/PROJECT.html') and render['katex_errors']==0
    tests=read(BASE/'test_acceptance.json'); assert tests['passed']>=868 and tests['failures']==0
    expected=dict(read(PARENT)['files'])
    expected[str(PARENT.relative_to(ROOT))]=digest(PARENT)
    expected.update(tests['test_files'])
    expected[tests['log_path']]=tests['log_sha256']
    plan=read(snapshot/'experiment_plan.json')
    expected.update(plan['input_dependencies'])
    for name,sha in plan['implementation'].items(): assert digest(ROOT/name)==sha,name
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name; dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copy2(ROOT/name,dest)
        assert digest(ROOT/name)==digest(dest)
        publication[name]=str(dest.relative_to(ROOT))
    for file in BASE.rglob('*'):
        if file.is_file() and file.name not in {'delivery_release.json','public_delivery_receipt.json','.account_writer.lock'}:
            expected[str(file.relative_to(ROOT))]=digest(file)
    for pattern in ['scripts/*v68.py','scripts/*v68.js','config/long_only_iteration_v68.yaml',
                    'src/quant_research/long_only_iteration.py','tests/test_long_only_iteration.py',
                    'docs/figures/long_only_v68/*.png']:
        for file in ROOT.glob(pattern): expected[str(file.relative_to(ROOT))]=digest(file)
    freeze_plan(BASE/'delivery_release.json',dict(
        status='SEALED_RESEARCH_LONG_ONLY_COMPARISON',accounts=50,files=expected,publication=publication,
        parent_delivery_sha256=digest(PARENT),new_fits=0,new_holdout_evaluations=0,
        frozen_evaluation_changed=False,production_approved=False,
        research_candidates=read(snapshot/'analysis/gate.json')['research_candidates'],source_sha256=digest(__file__)))
    verify()


if __name__=='__main__': main()
