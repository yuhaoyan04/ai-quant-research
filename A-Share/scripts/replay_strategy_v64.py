"""Isolated, hash-bound borrowing-scale scenario; never a locate certificate."""
import hashlib,json,shutil
from concurrent.futures import ThreadPoolExecutor
import replay_strategy_v63 as prior
import replay_capacity_engine_v64 as physical
import borrow_capacity_v64 as capacity
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_strategy_v64'


def setup():
    # Keep the completed500 namespace and all parent receipts immutable.
    original=ROOT/'data/processed/a_share_strategy_v63'
    prior.BASE=BASE/'setup63'
    for name in ('share_exchanges.json','exchange_valuation.json','merger_proofs/sources.json'):
        dest=prior.BASE/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(original/name,dest)
        assert digest(dest)==digest(original/name)
    prior.setup();prepared=prior.physical.P
    previous=json.loads((prepared/'snapshot.json').read_text())
    impl=dict(previous['implementation_sha256'])
    for name in ('scripts/borrow_capacity_v64.py','scripts/capacity_account_v64.py',
                 'scripts/replay_capacity_engine_v64.py','scripts/replay_strategy_v64.py',
                 'scripts/run_strategy_study_v64.py','scripts/audit_strategy_account_v64.py',
                 'config/strategy_capacity_v64.yaml'):
        impl[name]=digest(ROOT/name)
    lineage=dict(previous['lineage'],contract_parent_snapshot_sha256=digest(prepared/'snapshot.json'),
                 borrowing_market_release_sha256=digest(capacity.P/'release.json'))
    key=hashlib.sha256(json.dumps(dict(files=previous['files'],implementation=impl,lineage=lineage),sort_keys=True).encode()).hexdigest()[:16]
    physical.P=BASE/f'snapshot_{key}';(physical.P/'inputs').mkdir(parents=True,exist_ok=True)
    for name,sha in previous['files'].items():
        dest=physical.P/'inputs'/name
        if not dest.exists():shutil.copy2(prepared/'inputs'/name,dest)
        assert digest(dest)==sha
    physical.observed_bar=prior.observed_bar;physical.band=prior.band
    freeze_plan(physical.P/'snapshot.json',dict(files=previous['files'],implementation_sha256=impl,lineage=lineage,
        holdout_accessed=False,status='CONDITIONAL_MARKET_BORROW_SCALE_STUDY',
        base_engine_sha256=digest(ROOT/'scripts/replay_capacity_engine_v64.py'),historical_broker_inventory_observed=False))
    write_json(BASE/'active_snapshot.json',dict(path=str(physical.P),provisional=True))
    capacity.load_source()
    print('Borrow-scale snapshot',physical.P,flush=True)


def verify_execution_inputs():
    parent=prior.verify_execution_inputs()
    s=json.loads((physical.P/'snapshot.json').read_text())
    expected=dict(parent['files'])
    expected.update(s['implementation_sha256'])
    loan=capacity.P/'release.json'
    assert digest(loan)==s['lineage']['borrowing_market_release_sha256']
    expected[str(loan.relative_to(ROOT))]=digest(loan)
    expected.update(json.loads(loan.read_text())['files'])
    def check(pair):
        name,sha=pair;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,expected.items()))
    for name,sha in s['files'].items():assert digest(physical.P/'inputs'/name)==sha
    result=dict(files=expected,snapshot_sha256=digest(physical.P/'snapshot.json'),holdout_accessed=False)
    freeze_plan(physical.P/'execution_input_dependencies.json',result);return result
