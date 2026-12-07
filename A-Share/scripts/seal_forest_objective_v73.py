"""Seal 60 new fits and80 accounts on top of the immutable v72 release."""
import argparse,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

BASE=ROOT/'data/processed/a_share_forest_objective_v73'
PARENT=ROOT/'data/processed/a_share_liquidity_impact_v72/delivery_release.json'


def read(p):return json.loads(Path(p).read_text())


def verify():
    r=read(BASE/'delivery_release.json')
    def check(item):name,sha=item;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    if yaml.safe_load((ROOT/'config/current_research.yaml').read_text()).get('delivery_release')==str((BASE/'delivery_release.json').relative_to(ROOT)):
        for live,archive in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archive),live
    print('Verified:340 accepted research accounts,80 new research fits overall; frozen test unchanged',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    if args.verify or (BASE/'delivery_release.json').exists():verify();return
    snapshot=Path(read(BASE/'active_snapshot.json')['path']);accepted=read(snapshot/'analysis/acceptance.json')
    assert accepted['accounts']==80 and accepted['all_audited'] and accepted['all_long_only']
    assert accepted['max_control_nav_error']<1e-8 and len(accepted['exact_control_checks'])==20
    for name,sha in accepted['files'].items():assert digest(snapshot/'analysis'/name)==sha,name
    fit=read(BASE/'fit_acceptance.json');assert fit['fits']==60 and not fit['holdout_accessed']
    assert fit['source_sha256']==digest(ROOT/'scripts/audit_forest_objective_v73.py')
    for r in fit['results']:assert r['last_known']<r['cut'] and r['feature_count']==61
    assert not read(BASE/'outcome_boundary_acceptance.json')['holdout_outcomes_materialized']
    diagnosis=read(BASE/'prediction_comparison_acceptance.json');assert diagnosis['forecasts']==80 and not diagnosis['holdout_accessed']
    for name,sha in diagnosis['files'].items():assert digest(BASE/name)==sha,name
    tail=read(BASE/'predictor_tail_acceptance.json');assert tail['posthoc'] and tail['new_backtests']==0 and tail['select_before_label_mask']
    for name,sha in tail['files'].items():assert digest(BASE/name)==sha,name
    pub=read(BASE/'publication_evidence.json');assert pub['combined_accounts']==340 and pub['combined_new_fits']==80
    assert not pub['frozen_strategy_changed'] and pub['new_holdout_evaluations']==0
    expected=dict(read(PARENT)['files']);expected[str(PARENT.relative_to(ROOT))]=digest(PARENT)
    plan=read(snapshot/'experiment_plan.json');expected.update(plan['input_dependencies']);expected.update(plan['implementation'])
    fitplan=read(BASE/'fit_plan.json');expected.update(fitplan['inputs']);expected.update(fitplan['implementation'])
    expected.update(read(BASE/'liquidity_lineage.json')['sources'])
    render=read(BASE/'render_validation.json');assert render['source_sha256']==pub['report_sha256']==digest(ROOT/'PROJECT.md')
    assert render['html_sha256']==digest(ROOT/'docs/PROJECT.html') and render['katex_errors']==0
    tests=read(BASE/'test_acceptance.json');assert tests['passed']>=894 and tests['failures']==0
    expected.update(tests['test_files']);expected[tests['log_path']]=tests['log_sha256']
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        assert digest(ROOT/name)==digest(dest);publication[name]=str(dest.relative_to(ROOT))
    for file in BASE.rglob('*'):
        if file.is_file() and not file.name.startswith('.') and file.name not in {'delivery_release.json','public_delivery_receipt.json'}:
            expected[str(file.relative_to(ROOT))]=digest(file)
    for pattern in ['scripts/*v73.py','scripts/*v73.js','config/*v73.yaml','src/quant_research/forest_objective.py',
        'tests/test_forest_objective.py','tests/test_forest_objective_entry.py','docs/figures/forest_objective_v73/*.png']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=digest(file)
    freeze_plan(BASE/'delivery_release.json',dict(status='SEALED_RESEARCH_ONLY_FOREST_OBJECTIVE',files=expected,publication=publication,
        accounts=80,combined_accounts=340,new_research_fits=60,combined_new_fits=80,parent_delivery_sha256=digest(PARENT),
        new_holdout_evaluations=0,frozen_strategy_changed=False,production_approved=False,
        candidates=read(snapshot/'analysis/gate.json')['research_candidates'],source_sha256=digest(__file__)))
    verify()


if __name__=='__main__':main()
