"""Bind the new conditional-risk study and concise accepted-strategy report."""
import argparse,json,re,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

BASE=ROOT/'data/processed/a_share_account_risk_v74'
PARENT=ROOT/'data/processed/a_share_forest_objective_v73/delivery_release.json'


def read(path):return json.loads(Path(path).read_text())


def verify():
    r=read(BASE/'delivery_release.json')
    def check(item):
        name,sha=item
        assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    if current.get('delivery_release')==str((BASE/'delivery_release.json').relative_to(ROOT)):
        for live,archive in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archive),live
    print('Verified:50 audited account-risk controls; concise accepted strategy; no new reserved-period evaluation.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    if args.verify or (BASE/'delivery_release.json').exists():verify();return
    snapshot=Path(read(BASE/'active_snapshot.json')['path']);plan=read(snapshot/'experiment_plan.json')
    accepted=read(snapshot/'analysis/acceptance.json');pub=read(BASE/'publication_evidence.json')
    assert accepted['accounts']==50 and accepted['all_audited'] and accepted['all_long_only']
    assert len(accepted['exact_control_checks'])==20 and accepted['max_control_nav_error']==0
    assert accepted['source_sha256']==digest(ROOT/'scripts/analyze_account_risk_v74.py')
    assert accepted['plan_sha256']==digest(snapshot/'experiment_plan.json')
    for name,sha in accepted['files'].items():assert digest(snapshot/'analysis'/name)==sha,name
    assert not plan['new_holdout_access'] and plan['new_model_fits']==0
    if (BASE/'engineering_mark_precedence_attempt1').exists():
        repair=read(BASE/'risk_mark_revision_acceptance.json')
        assert len(repair['results'])==50 and repair['economic_specifications_unchanged']
        assert repair['source_sha256']==digest(ROOT/'scripts/compare_risk_mark_revision_v74.py')
        assert repair['new_helper_sha256']==digest(ROOT/'src/quant_research/account_risk_study.py')
    assert not pub['frozen_strategy_changed'] and pub['new_holdout_evaluations']==0
    assert pub['only_accepted_strategy_in_main_report'] and not pub['experiments_appended']
    assert pub['current_lines']<=240 and pub['current_characters']<=15000
    rendered=read(BASE/'render_validation.json')
    assert rendered['katex_errors']==0 and rendered['source_sha256']==pub['report_sha256']==digest(ROOT/'PROJECT.md')
    assert rendered['html_sha256']==pub['html_sha256']==digest(ROOT/'docs/PROJECT.html')
    assert pub['current_config_sha256']==digest(ROOT/'config/current_research.yaml')
    tests=read(BASE/'test_acceptance.json');assert tests['passed']>=903 and tests['failures']==0
    expected=dict(read(PARENT)['files']);expected[str(PARENT.relative_to(ROOT))]=digest(PARENT)
    expected.update(plan['input_dependencies']);expected.update(plan['implementation'])
    expected.update(tests['test_files']);expected[tests['log_path']]=tests['log_sha256']
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        assert digest(ROOT/name)==digest(dest);publication[name]=str(dest.relative_to(ROOT))
    for file in BASE.rglob('*'):
        if file.is_file() and not file.name.startswith('.') and file.name not in {'delivery_release.json','public_delivery_receipt.json'}:
            expected[str(file.relative_to(ROOT))]=digest(file)
    for pattern in ['scripts/*v74.py','scripts/*v74.js','config/*v74.yaml',
        'src/quant_research/account_risk*.py','tests/test_account_risk*.py','docs/figures/final_strategy_v74/*.png']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=digest(file)
    for name in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',(ROOT/'PROJECT.md').read_text()):
        expected[name]=digest(ROOT/name)
    freeze_plan(BASE/'delivery_release.json',dict(status='SEALED_RESEARCH_AND_CONCISE_ACCEPTED_STRATEGY',
        files=expected,publication=publication,accounts=50,combined_post_v68_accounts=390,new_fits=0,
        new_holdout_evaluations=0,frozen_strategy_changed=False,production_approved=False,
        research_candidates=read(snapshot/'analysis/gate.json')['research_candidates'],
        parent_delivery_sha256=digest(PARENT),source_sha256=digest(__file__)))
    verify()


if __name__=='__main__':main()
