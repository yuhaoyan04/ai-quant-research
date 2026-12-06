"""Joint immutable research seal; numerical acceptance does not prove locates."""
import argparse,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

P=ROOT/'data/processed/a_share_strategy_v65'


def read(p):return json.loads(p.read_text())


def verify():
    r=read(P/'delivery_release.json');assert not r['holdout_accessed'] and not r['production_approved']
    def check(item):
        name,sha=item;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    active=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    if active.get('delivery_release')==str((P/'delivery_release.json').relative_to(ROOT)):
        for live,archived in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archived),live
    print('Strategy delivery verified:',r['accounts'],'accounts;',r['ledger_hashes'],'ledger hashes; sealed2025+; broker locates unobserved',flush=True)
    return r


def seal():
    if (P/'delivery_release.json').exists():return verify()
    expected={};accounts=0;hashes=0
    def add(path):
        path=Path(path);expected[str(path.relative_to(ROOT))]=digest(path)
    for version in (63,64,65):
        root=ROOT/f'data/processed/a_share_strategy_v{version}';add(root/'active_snapshot.json')
        s=Path(read(root/'active_snapshot.json')['path']);a=read(s/'analysis/acceptance.json')
        assert a['accounts']==(500 if version==63 else 70 if version==64 else 30) and not a['holdout_accessed']
        assert a['journal_sha256']==digest(s/'all_status.json') and a['plan_sha256']==digest(s/'experiment_plan.json')
        accounts+=a['accounts'];hashes+=a['ledger_hashes']
        deps=read(s/'execution_input_dependencies.json');expected.update(deps['files'])
        for name in ('snapshot.json','experiment_plan.json','execution_input_dependencies.json','all_status.json',
                     'analysis/acceptance.json','stale_inventory_review.json','stale_inventory_review_candidates.csv'):add(s/name)
        stale=read(s/'stale_inventory_review.json');assert stale['candidates']==0 and stale['audited_accounts_inspected']==a['accounts']
        for name,sha in a['files'].items():assert digest(s/'analysis'/name)==sha;add(s/'analysis'/name)
        for row in a['account_receipts']:
            folder=s/'accounts'/row['id'];receipt=read(folder/'receipt.json')
            assert digest(folder/'receipt.json')==row['receipt_sha256'] and digest(folder/'physical_accounting_acceptance.json')==row['audit_sha256']
            add(folder/'receipt.json');add(folder/'physical_accounting_acceptance.json')
            for name,sha in receipt['files'].items():expected[str((folder/name).relative_to(ROOT))]=sha
        for name,sha in read(s/'snapshot.json')['files'].items():expected[str((s/'inputs'/name).relative_to(ROOT))]=sha
    assert accounts==600 and hashes==8930
    parent=ROOT/'data/processed/a_share_full_rebuild_v60/delivery_release.json';add(parent)
    # Verify the immutable parent release's pinned reports/algorithms/evidence;
    # raw market tables and model dependencies are separately pinned above.
    expected.update(read(parent)['files'])
    for name in ('scripts/analyze_strategy_v63.py','scripts/analyze_strategy_v64.py','scripts/analyze_strategy_v65.py','scripts/publish_strategy_v65.py',
                 'scripts/render_strategy_report_v65.js','scripts/seal_strategy_v65.py','scripts/run_strategy_research_v65.py',
                 'scripts/run_current_research.py','scripts/collect_share_exchange_v63.py','config/share_exchanges_v63.yaml',
                 'pyproject.toml','requirements-dev.lock'):
        add(ROOT/name)
    evidence=read(P/'publication_evidence.json');assert evidence['report_sha256']==digest(ROOT/'PROJECT.md')
    add(P/'publication_evidence.json');render=read(P/'render_validation.json')
    assert render['source_sha256']==digest(ROOT/'PROJECT.md') and render['html_sha256']==digest(ROOT/'docs/PROJECT.html')
    assert render['katex_errors']==0 and render['all_figures_embedded'];add(P/'render_validation.json')
    for path in (ROOT/'docs/figures').rglob('*.png'):add(path)
    # Current documents can later evolve; this release verifies archived copies.
    publication={}
    for live in ('PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html'):
        dest=P/'publication'/live;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/live,dest)
        assert digest(dest)==digest(ROOT/live);add(dest);publication[live]=str(dest.relative_to(ROOT))
    test=P/'test_acceptance.json';t=read(test);assert t['failures']==0 and t['passed']>=851;add(test);expected.update(t['test_files'])
    freeze_plan(P/'delivery_release.json',dict(status='RESEARCH_STRATEGY_AND_BORROW_COST_SCENARIOS_ACCEPTED',
        accounts=accounts,ledger_hashes=hashes,files=expected,publication=publication,
        source_sha256=digest(__file__),holdout_accessed=False,production_approved=False,
        historical_broker_inventory_observed=False,borrow_fee_rates_are_contract_scenarios=True,
        private_dividend_tax_included=False,independent_validation=False))
    return verify()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    verify() if a.verify else seal()
