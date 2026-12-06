"""Archive a descriptive addendum while preserving every v66 result and source."""
import argparse,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
P=ROOT/'data/processed/a_share_posthoc_attribution_v67'
F=ROOT/'data/processed/a_share_final_holdout_v66'


def read(path):return json.loads(Path(path).read_text())


def verify():
    r=read(P/'delivery_release.json');assert r['new_fits']==r['new_backtests']==0
    def check(item):name,sha=item;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    if yaml.safe_load((ROOT/'config/current_research.yaml').read_text()).get('delivery_release')==str((P/'delivery_release.json').relative_to(ROOT)):
        for live,archive in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archive),live
    print('Posthoc addendum verified:24 saved ledgers; frozen strategies and v66 results unchanged',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    if args.verify or (P/'delivery_release.json').exists():verify();return
    expected=dict(read(F/'delivery_release.json')['files']);expected[str((F/'delivery_release.json').relative_to(ROOT))]=digest(F/'delivery_release.json')
    a=read(P/'acceptance.json');assert a['accounts']==24 and a['all_daily_leg_pnl_reconciled'] and a['no_models_or_backtests_run']
    assert a['max_pnl_error_cny']<.01
    assert read(P/'plan.json')['module_sha256']==digest(ROOT/'src/quant_research/leg_attribution.py')
    pub=read(P/'publication_evidence.json');render=read(P/'render_validation.json')
    assert pub['report_sha256']==render['source_sha256']==digest(ROOT/'PROJECT.md') and render['katex_errors']==0
    assert render['html_sha256']==digest(ROOT/'docs/PROJECT.html')
    test=read(P/'test_acceptance.json');assert test['passed']>=862 and test['failures']==0;expected.update(test['test_files'])
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=P/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        assert digest(ROOT/name)==digest(dest);publication[name]=str(dest.relative_to(ROOT))
    for file in P.rglob('*'):
        if file.is_file() and file.name!='delivery_release.json':expected[str(file.relative_to(ROOT))]=digest(file)
    for pattern in ['scripts/*v67.py','scripts/*v67.js','src/quant_research/leg_attribution.py',
                    'config/posthoc_attribution_v67.yaml','tests/test_leg_attribution.py','docs/figures/posthoc_v67/*.png']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=digest(file)
    freeze_plan(P/'delivery_release.json',dict(status='SEALED_POSTHOC_EXPLANATION',accounts=24,files=expected,publication=publication,
        new_fits=0,new_backtests=0,strategy_or_result_changed=False,production_approved=False,
        parent_delivery_sha256=digest(F/'delivery_release.json'),source_sha256=digest(__file__)))
    verify()


if __name__=='__main__':main()
