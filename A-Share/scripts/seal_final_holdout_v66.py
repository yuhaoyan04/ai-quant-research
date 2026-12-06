"""Immutable final four-account verification, including parent research lineage."""
import argparse,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
P=ROOT/'data/processed/a_share_final_holdout_v66'


def read(p):return json.loads(p.read_text())


def verify():
    r=read(P/'delivery_release.json')
    assert r['holdout_accessed'] and r['accounts']==4 and not r['production_approved']
    def check(pair):name,sha=pair;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,r['files'].items()))
    if yaml.safe_load((ROOT/'config/current_research.yaml').read_text()).get('delivery_release')==str((P/'delivery_release.json').relative_to(ROOT)):
        for live,archived in r['publication'].items():assert digest(ROOT/live)==digest(ROOT/archived),live
    assert yaml.safe_load((ROOT/'config/research_access_policy.yaml').read_text())['holdout']['state']=='SEALED'
    print('Final reserved-period delivery verified:4 fixed accounts, no retuning, explicit conditional borrowing',flush=True)
    return r


def seal():
    if (P/'delivery_release.json').exists():return verify()
    snapshot=Path(read(P/'active_snapshot.json')['path']);s=read(snapshot/'snapshot.json');a=read(snapshot/'analysis/acceptance.json')
    assert a['accounts']==4 and a['no_selection_or_retuning'] and a['historical_reserved_period_not_pristine']
    parent=ROOT/'data/processed/a_share_strategy_v65/delivery_release.json';expected=dict(read(parent)['files'])
    expected.update(read(P/'preregistration_archive.json')['files'])
    for name,sha in read(P/'preregistration.json')['files'].items():
        archive=P/'preregistered'/name
        assert digest(archive)==sha,name
        if name not in {'PROJECT.md','config/current_research.yaml'}:expected[name]=sha
    def add(path):expected[str(Path(path).relative_to(ROOT))]=digest(path)
    add(parent);expected.update(s['implementation_sha256']);expected.update(s['input_files'])
    for n in ['active_snapshot.json','preregistration.json','preregistration_archive.json','fit_plan.json','fit_acceptance.json']:
        add(P/n)
    integrity=read(P/'evaluation_integrity.json');assert integrity['status']=='PASSED'
    add(P/'evaluation_integrity.json');expected.update(integrity['failures_retained'])
    for n in ['snapshot.json','experiment_plan.json','all_status.json','stale_inventory_review.json','stale_inventory_review_candidates.csv','analysis/acceptance.json']:
        add(snapshot/n)
    stale=read(snapshot/'stale_inventory_review.json');assert stale['audited_accounts_inspected']==4 and stale['candidates']==0
    for name,sha in a['files'].items():assert digest(snapshot/'analysis'/name)==sha;add(snapshot/'analysis'/name)
    ledgers=0
    for r in a['account_receipts']:
        folder=snapshot/'accounts'/r['id'];receipt=read(folder/'receipt.json')
        assert digest(folder/'receipt.json')==r['receipt_sha256'] and digest(folder/'physical_accounting_acceptance.json')==r['audit_sha256']
        add(folder/'receipt.json');add(folder/'physical_accounting_acceptance.json')
        for name,sha in receipt['files'].items():assert digest(folder/name)==sha;add(folder/name);ledgers+=1
    for name,sha in s['registry_files'].items():assert digest(snapshot/'inputs'/name)==sha;add(snapshot/'inputs'/name)
    render=read(P/'render_validation.json');assert render['katex_errors']==0 and render['all_figures_embedded']
    assert render['source_sha256']==digest(ROOT/'PROJECT.md') and render['html_sha256']==digest(ROOT/'docs/PROJECT.html')
    evidence=read(P/'publication_evidence.json');assert evidence['report_sha256']==digest(ROOT/'PROJECT.md')
    for name in ['render_validation.json','publication_evidence.json','test_acceptance.json']:add(P/name)
    tests=read(P/'test_acceptance.json');assert tests['failures']==0 and tests['passed']>=856;expected.update(tests['test_files'])
    for pattern in ['scripts/*v66.py','scripts/*v66.js','docs/figures/final_holdout_v66/*.png']:
        for file in ROOT.glob(pattern):add(file)
    publication={}
    for live in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=P/'publication'/live;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/live,dest)
        assert digest(dest)==digest(ROOT/live);add(dest);publication[live]=str(dest.relative_to(ROOT))
    import pandas as pd
    performance=pd.read_csv(snapshot/'analysis/accounts.csv')
    funding={r.id:dict(deficit_days=int(r.margin_deficit_days),max_deficit_cny=float(r.max_margin_deficit)) for r in performance.itertuples()}
    freeze_plan(P/'delivery_release.json',dict(status='FINAL_FIXED_HISTORICAL_RESERVED_PERIOD_EVALUATION',accounts=4,
        ledger_hashes=ledgers,files=expected,publication=publication,holdout_accessed=True,production_approved=False,
        historical_broker_inventory_observed=False,contract_cost_scenarios=True,private_dividend_tax_included=False,
        independent_validation=False,model_selection_after_results=False,source_sha256=digest(__file__),
        margin_pressure_by_account=funding,all_margin_requirements_met=bool(performance.margin_deficit_days.eq(0).all()),
        period=['2025-01-02','2026-11-25'],parent_delivery_sha256=digest(parent)))
    return verify()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    verify() if a.verify else seal()
