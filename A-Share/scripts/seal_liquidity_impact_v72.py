"""Append the accepted convex-impact study to its immutable v71 parent."""
import argparse,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

BASE=ROOT/'data/processed/a_share_liquidity_impact_v72'
PARENT=ROOT/'data/processed/a_share_finance_dependence_v71/delivery_release.json'


def read(p):return json.loads(Path(p).read_text())


def verify():
    r=read(BASE/'delivery_release.json')
    def check(item):name,sha=item;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    if yaml.safe_load((ROOT/'config/current_research.yaml').read_text()).get('delivery_release')==str((BASE/'delivery_release.json').relative_to(ROOT)):
        for live,archive in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archive),live
    print('Verified:260 accepted research accounts,20 research fits,frozen evaluation unchanged',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    if args.verify or (BASE/'delivery_release.json').exists():verify();return
    snapshot=Path(read(BASE/'active_snapshot.json')['path']);accepted=read(snapshot/'analysis/acceptance.json')
    assert accepted['accounts']==60 and accepted['all_audited'] and accepted['all_long_only']
    assert accepted['max_control_nav_error']<1e-8 and len(accepted['exact_control_checks'])==20
    for name,sha in accepted['files'].items():assert digest(snapshot/'analysis'/name)==sha,name
    pub=read(BASE/'publication_evidence.json');assert pub['combined_accounts']==260 and pub['new_holdout_evaluations']==0
    expected=dict(read(PARENT)['files']);expected[str(PARENT.relative_to(ROOT))]=digest(PARENT)
    plan=read(snapshot/'experiment_plan.json');expected.update(plan['input_dependencies']);expected.update(plan['implementation'])
    assert read(BASE/'history_acceptance.json')['strictly_lagged']
    repair=read(BASE/'engineering_solver_attempt1/repair_evidence.json')
    assert repair['no_objective_or_parameter_change'] and repair['history_function_unchanged'] and repair['current_guard_error']<1e-7
    render=read(BASE/'render_validation.json');assert render['source_sha256']==pub['report_sha256']==digest(ROOT/'PROJECT.md')
    assert render['html_sha256']==digest(ROOT/'docs/PROJECT.html') and render['katex_errors']==0
    tests=read(BASE/'test_acceptance.json');assert tests['passed']>=891 and tests['failures']==0
    expected.update(tests['test_files']);expected[tests['log_path']]=tests['log_sha256']
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        assert digest(ROOT/name)==digest(dest);publication[name]=str(dest.relative_to(ROOT))
    for file in BASE.rglob('*'):
        if file.is_file() and not file.name.startswith('.') and file.name not in {'delivery_release.json','public_delivery_receipt.json'}:
            expected[str(file.relative_to(ROOT))]=digest(file)
    for pattern in ['scripts/*v72.py','scripts/*v72.js','config/liquidity_impact_v72.yaml',
                    'src/quant_research/liquidity_impact_weights.py','tests/test_liquidity_impact_weights.py',
                    'tests/test_impact_stationarity_v72.py','tests/test_liquidity_impact_entry.py','docs/figures/liquidity_impact_v72/*.png']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=digest(file)
    freeze_plan(BASE/'delivery_release.json',dict(status='SEALED_RESEARCH_ONLY_CAUSAL_IMPACT',files=expected,publication=publication,
        accounts=60,combined_accounts=260,parent_delivery_sha256=digest(PARENT),new_research_fits_in_parent=20,
        new_holdout_evaluations=0,frozen_strategy_changed=False,production_approved=False,
        candidates=read(snapshot/'analysis/gate.json')['research_candidates'],source_sha256=digest(__file__)))
    verify()


if __name__=='__main__':main()
