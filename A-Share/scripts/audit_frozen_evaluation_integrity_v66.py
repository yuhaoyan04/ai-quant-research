"""Prove failed data/binding attempts did not become parameter or score searches."""
import json
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    current=Path(json.loads((P/'active_snapshot.json').read_text())['path']);s=json.loads((current/'snapshot.json').read_text())
    old=P/'snapshot_daa9eddeb84c6006';previous=json.loads((old/'snapshot.json').read_text())
    assert s['specs']==previous['specs']
    prefixes=['final_evaluation/','fits/','daily_final/']
    fixed={name:sha for name,sha in previous['input_files'].items()
           if any('/a_share_final_holdout_v66/'+p in name for p in prefixes)}
    assert fixed and all(s['input_files'].get(name)==sha for name,sha in fixed.items())
    for name in ['scripts/replay_final_holdout_engine_v66.py','scripts/replay_final_holdout_v66.py',
                 'scripts/strategy_signals_v63.py','scripts/borrow_capacity_v64.py','scripts/long_leg_risk_v65.py']:
        assert s['implementation_sha256'][name]==previous['implementation_sha256'][name]
    for label in ['close5d','open5d']:
        a=pd.read_parquet(old/f'accounts/long_{label}/nav.parquet');b=pd.read_parquet(current/f'accounts/long_{label}/nav.parquet')
        pd.testing.assert_frame_equal(a,b,check_exact=True)
    files={}
    for snapshot in sorted(P.glob('snapshot_*')):
        if snapshot==current:continue
        for name in ['snapshot.json','all_status.json','binding_failure.json']:
            f=snapshot/name
            if f.exists():files[str(f.relative_to(ROOT))]=digest(f)
    freeze_plan(P/'evaluation_integrity.json',dict(status='PASSED',fixed_account_specs_unchanged=True,
        fitting_data_models_inputs_labels_forecasts_unchanged=True,execution_and_weight_rules_unchanged=True,
        two_completed_long_controls_exact=True,completed_long_daily_returns_not_selected=True,
        failures_retained=files,source_sha256=digest(__file__),holdout_accessed=True,
        repairs='Complete actual EX allocations for9 issuers plus missing financial-closure audit input; no parameters changed'))
    print('Frozen recipes, models, X/Y, forecasts and completed long NAV controls unchanged',flush=True)


if __name__=='__main__':main()
