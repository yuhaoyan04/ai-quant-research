"""Bind all 200 accounts,20 new fits and report without touching frozen tests."""
import argparse,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

BASE=ROOT/'data/processed/a_share_finance_dependence_v71'
PARENT=ROOT/'data/processed/a_share_long_only_v68/delivery_release.json'


def read(p):return json.loads(Path(p).read_text())


def verify():
    r=read(BASE/'delivery_release.json')
    def check(item):
        name,sha=item;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    if yaml.safe_load((ROOT/'config/current_research.yaml').read_text()).get('delivery_release')==str((BASE/'delivery_release.json').relative_to(ROOT)):
        for live,archive in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archive),live
    print('Verified:200 audited research accounts,20 audited fits,frozen evaluation unchanged',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    if args.verify or (BASE/'delivery_release.json').exists():verify();return
    expected=dict(read(PARENT)['files']);expected[str(PARENT.relative_to(ROOT))]=digest(PARENT)
    pub=read(BASE/'publication_evidence.json');assert pub['accounts']==200 and pub['new_research_fits']==20
    assert pub['new_holdout_evaluations']==0 and not pub['frozen_strategy_changed']
    fit=read(BASE/'fit_acceptance.json');assert fit['fits']==20 and not fit['holdout_accessed']
    assert fit['source_sha256']==digest(ROOT/'scripts/audit_finance_fits_v71.py')
    fitplan=read(BASE/'fit_plan.json')
    expected.update(fitplan['inputs']);expected.update(fitplan['implementation'])
    counts=[]
    for group,row in pub['groups'].items():
        snapshot=ROOT/row['snapshot'];accepted=read(snapshot/'analysis/acceptance.json')
        assert digest(snapshot/'analysis/acceptance.json')==row['acceptance_sha256']
        assert accepted['all_audited'] and accepted['all_long_only'] and not accepted['holdout_accessed']
        assert accepted['max_control_nav_error']<1e-8 and len(accepted['exact_control_checks'])==10
        plan=read(snapshot/'experiment_plan.json');expected.update(plan['input_dependencies']);expected.update(plan['implementation'])
        for name,sha in accepted['files'].items():assert digest(snapshot/'analysis'/name)==sha,name
        counts.append(accepted['accounts'])
    assert sorted(counts)==[40,70,90]
    render=read(BASE/'render_validation.json');assert render['source_sha256']==pub['report_sha256']==digest(ROOT/'PROJECT.md')
    assert render['html_sha256']==digest(ROOT/'docs/PROJECT.html') and render['katex_errors']==0
    tests=read(BASE/'test_acceptance.json');assert tests['passed']>=884 and tests['failures']==0
    expected.update(tests['test_files']);expected[tests['log_path']]=tests['log_sha256']
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        assert digest(ROOT/name)==digest(dest);publication[name]=str(dest.relative_to(ROOT))
    for directory in ['a_share_actual_inventory_v69','a_share_long_signal_v70','a_share_finance_dependence_v71']:
        for file in (ROOT/'data/processed'/directory).rglob('*'):
            if file.is_file() and not file.name.startswith('.') and file.name not in {'delivery_release.json','public_delivery_receipt.json'}:
                expected[str(file.relative_to(ROOT))]=digest(file)
    for pattern in ['scripts/*v69.py','scripts/*v70.py','scripts/*v71.py','scripts/*v71.js',
        'config/actual_inventory_v69.yaml','config/long_signal_v70.yaml','config/*v71.yaml',
        'src/quant_research/actual_inventory_cost.py','src/quant_research/long_signal_ablation.py','src/quant_research/finance_subset.py',
        'tests/test_actual_inventory_cost.py','tests/test_long_signal_ablation.py','tests/test_finance_subset.py',
        'docs/figures/deep_long_v71/*.png']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=digest(file)
    freeze_plan(BASE/'delivery_release.json',dict(status='SEALED_RESEARCH_ONLY_DEEP_LONG',files=expected,publication=publication,
        accounts=200,new_research_fits=20,new_holdout_evaluations=0,frozen_strategy_changed=False,production_approved=False,
        parent_delivery_sha256=digest(PARENT),source_sha256=digest(__file__),
        candidates={g:read(ROOT/row['snapshot']/'analysis/gate.json')['research_candidates'] for g,row in pub['groups'].items()}))
    verify()


if __name__=='__main__':main()
