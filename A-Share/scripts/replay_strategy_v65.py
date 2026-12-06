"""Isolate the30 risk-upgrade accounts without rewriting any accepted parent."""
import hashlib,json,shutil
import replay_strategy_v64 as prior
import replay_long_leg_engine_v65 as physical
import borrow_capacity_v64 as capacity
from long_leg_risk_v65 import portfolio_weights
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_strategy_v65'


def setup():
    prior.BASE=BASE/'setup64';prior.setup();prepared=prior.physical.P
    s=json.loads((prepared/'snapshot.json').read_text());impl=dict(s['implementation_sha256'])
    for name in ('scripts/long_leg_risk_v65.py','scripts/replay_long_leg_engine_v65.py','scripts/replay_strategy_v65.py',
                 'scripts/run_strategy_study_v65.py','scripts/audit_strategy_account_v65.py','config/strategy_long_leg_v65.yaml'):
        impl[name]=digest(ROOT/name)
    lineage=dict(s['lineage'],capacity_parent_snapshot_sha256=digest(prepared/'snapshot.json'))
    key=hashlib.sha256(json.dumps(dict(files=s['files'],implementation=impl,lineage=lineage),sort_keys=True).encode()).hexdigest()[:16]
    physical.P=BASE/f'snapshot_{key}';(physical.P/'inputs').mkdir(parents=True,exist_ok=True)
    for name,sha in s['files'].items():
        dest=physical.P/'inputs'/name
        if not dest.exists():shutil.copy2(prepared/'inputs'/name,dest)
        assert digest(dest)==sha
    physical.observed_bar=prior.physical.observed_bar;physical.band=prior.physical.band
    capacity.base_weights=portfolio_weights
    freeze_plan(physical.P/'snapshot.json',dict(files=s['files'],implementation_sha256=impl,lineage=lineage,
        holdout_accessed=False,status='PAIRED_LONG_LEG_RISK_STUDY',base_engine_sha256=digest(ROOT/'scripts/replay_long_leg_engine_v65.py'),historical_broker_inventory_observed=False))
    write_json(BASE/'active_snapshot.json',dict(path=str(physical.P),provisional=True))
    print('Long-leg risk snapshot',physical.P,flush=True)


def verify_execution_inputs():
    deps=prior.verify_execution_inputs();s=json.loads((physical.P/'snapshot.json').read_text())
    expected=dict(deps['files']);expected.update(s['implementation_sha256'])
    for name,sha in expected.items():assert digest(ROOT/name)==sha,name
    result=dict(files=expected,snapshot_sha256=digest(physical.P/'snapshot.json'),holdout_accessed=False)
    freeze_plan(physical.P/'execution_input_dependencies.json',result);return result
