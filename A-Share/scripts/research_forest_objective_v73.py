"""New long-only accounts; immutable Data60 forecasts and v63 execution rules.

Matching, shareholder accounting and held-out outcomes are unchanged; only pre-order portfolio decisions differ.
One process owns each account; the parent freezes the entire matrix first.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import traceback

os.environ['PAIRED_RESEARCH_CONFIG'] = 'config/end_to_end_v60.yaml'
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.convex_risk_weights import risk_weights
from forest_objective_predictions_v73 import objective_specs as planned_specs
from forest_objective_predictions_v73 import predictions_for as signal_predictions, SIGNAL_DIAGNOSTICS
from quant_research.research_boundary import require_sealed_research_policy, assert_research_dates
from quant_research.research_review import digest, freeze_plan, verify_cached_bundle
from fit_rich_factor_study import write_json
from replay_strategy_v63 import setup as setup_parent, physical as parent_engine, verify_execution_inputs
import replay_strategy_engine_v69 as physical
from quant_research.actual_inventory_cost import reference_quantity
from run_strategy_study_v62 import checked_forecasts as original_checked_forecasts
from strategy_signals_v63 import features, market_sigma
from audit_strategy_account_v63 import audit, load_raw_context

BASE = ROOT / 'data/processed/a_share_forest_objective_v73'
CONFIG = ROOT / 'config/forest_objective_portfolio_v73.yaml'
SPEC = None
DIAGNOSTICS = []



def checked_forecasts():
    original=original_checked_forecasts()
    plan=json.loads((BASE/'fit_plan.json').read_text())
    acceptance=json.loads((BASE/'fit_acceptance.json').read_text())
    assert acceptance['fits']==60 and not acceptance['holdout_accessed']
    assert acceptance['source_sha256']==digest(ROOT/'scripts/audit_forest_objective_v73.py')
    assert acceptance['plan_sha256']==digest(BASE/'fit_plan.json')
    for name,sha in plan['implementation'].items(): assert digest(ROOT/name)==sha,name
    status=json.loads((BASE/'fit_status.json').read_text())
    assert status['finished']==60 and all(r['status']=='COMPLETE' for r in status['results'])
    files={}
    for label,model,pool,recipe,cut in plan['tasks']:
        folder=BASE/'fits'/f'{label}__{model}__{pool}__{recipe}__{cut}'
        receipt=json.loads((folder/'receipt.json').read_text())
        verify_cached_bundle(folder,receipt)
        assert receipt['plan_sha256']==digest(BASE/'fit_plan.json')
        assert receipt['result']['last_known']<cut and receipt['result']['last_training_signal']<cut
        files[str(folder.relative_to(ROOT))]=dict(receipt_sha256=digest(folder/'receipt.json'),files=receipt['files'])
    return dict(parent=original,new_fits=files,fit_plan_sha256=digest(BASE/'fit_plan.json'),
                fit_acceptance_sha256=digest(BASE/'fit_acceptance.json'))

def setup():
    setup_parent()
    for name in ('PhysicalAccount', 'observed_bar', 'band', 'predictions_for'):
        setattr(physical, name, getattr(parent_engine, name))
    physical.P = parent_engine.P
    physical.predictions_for = signal_predictions


def portfolio_weights(selected, scores, rows, kind, direction, old_target, budget, *, decision):
    if not selected:
        return np.array([])
    if kind != 'minvar_turnover' or direction != 1:
        raise ValueError('The declared study is strictly long-only minvar')
    execution = rows[selected[0]].trade_date
    signal = physical.CTX['previous'][execution]
    assert signal < execution < date(2025, 1, 1)
    f = features(signal)
    ix = [f['index'][s] for s in selected]
    beta = f['raw'][ix, f['names'].index('market_beta_60d')]
    residual = f['raw'][ix, f['names'].index('market_residual_vol_60d')]
    basis = SPEC['cost_reference']
    quantities = [reference_quantity(s, old_target, decision, basis) for s in selected]
    prior = [q * rows[s].decision_quote / max(1, budget) for s, q in zip(selected, quantities)]
    w, info = risk_weights([scores[s] for s in selected], beta, residual,
                          market_sigma(signal), prior, turnover_cost=SPEC['turnover_cost'],
                          beta_cap=SPEC['beta_cap'], name_cap=SPEC['stock_cap'])
    DIAGNOSTICS.append(dict(execution_date=execution, feature_date=signal, cost_reference=basis,
        negative_reference_names=int(sum(q<0 for q in quantities)),
        prior_reference_sum=float(sum(prior)),
        target_reference_gap_l1=float(sum(abs(q-old_target.get(s,0))*rows[s].decision_quote/max(1,budget)
                                           for s,q in zip(selected,quantities))), **info))
    return w


def one(spec):
    global SPEC
    SPEC = spec
    DIAGNOSTICS.clear()
    SIGNAL_DIAGNOSTICS.clear()
    out = physical.P / 'accounts' / spec['id']
    try:
        result = physical.attempt(spec)
        if result['status'] != 'REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT':
            return dict(id=spec['id'], **result)
        receipt = json.loads((out / 'receipt.json').read_text())
        diag = out / 'portfolio_diagnostics.parquet'
        if 'portfolio_diagnostics.parquet' not in receipt['files']:
            if not DIAGNOSTICS:
                raise ValueError('Completed account lacks optimizer provenance; retain and review')
            pd.DataFrame(DIAGNOSTICS).to_parquet(diag, index=False)
            receipt['files'][diag.name] = digest(diag)
            receipt['portfolio_source_sha256'] = digest(__file__)
            write_json(out / 'receipt.json', receipt)
        signal_diag = out / 'signal_diagnostics.parquet'
        if signal_diag.name not in receipt['files']:
            pd.DataFrame(SIGNAL_DIAGNOSTICS).to_parquet(signal_diag, index=False)
            receipt['files'][signal_diag.name] = digest(signal_diag)
            write_json(out / 'receipt.json', receipt)
        verify_cached_bundle(out, receipt)
        accepted_path = out / 'physical_accounting_acceptance.json'
        accepted = json.loads(accepted_path.read_text()) if accepted_path.exists() else {}
        if accepted.get('receipt_sha256') != digest(out / 'receipt.json'):
            accepted = audit(out)
        assert accepted['source_sha256'] == digest(ROOT / 'scripts/audit_strategy_account_v63.py')
        return dict(id=spec['id'], status='AUDITED', result=receipt['result'],
                    receipt_sha256=digest(out / 'receipt.json'), audit_sha256=digest(accepted_path))
    except Exception as error:
        return dict(id=spec['id'], status='FAILED_RETAINED', error=repr(error), traceback=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    specs = planned_specs(cfg)
    forecasts = checked_forecasts()
    setup()
    parent = physical.P
    deps = verify_execution_inputs()
    assert_research_dates(physical.CTX['days'])
    impl = {name: digest(ROOT / name) for name in (
        'scripts/research_forest_objective_v73.py', 'src/quant_research/long_only_iteration.py',
        'src/quant_research/actual_inventory_cost.py', 'scripts/replay_strategy_engine_v69.py',
        'src/quant_research/long_signal_ablation.py', 'scripts/forest_objective_predictions_v73.py',
        'src/quant_research/finance_subset.py', 'scripts/fit_forest_objective_v73.py','config/forest_objective_v73.yaml','src/quant_research/forest_objective.py',
        'scripts/audit_forest_objective_v73.py',
        'config/forest_objective_portfolio_v73.yaml')}
    snapshot = dict(parent_snapshot_sha256=digest(parent / 'snapshot.json'),
                    parent_input_dependencies_sha256=digest(parent / 'execution_input_dependencies.json'),
                    implementation=impl, forecasts=forecasts, holdout_accessed=False,
                    new_models_fitted=0, specs=specs)
    key = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[:16]
    physical.P = BASE / f'snapshot_{key}'
    (physical.P / 'inputs').mkdir(parents=True, exist_ok=True)
    for source in (parent / 'inputs').iterdir():
        if not source.is_file():
            continue
        dest = physical.P / 'inputs' / source.name
        if not dest.exists():
            shutil.copy2(source, dest)
        assert digest(source) == digest(dest)
    snapshot['files'] = {f.name: digest(f) for f in (physical.P / 'inputs').iterdir()}
    freeze_plan(physical.P / 'snapshot.json', snapshot)
    freeze_plan(physical.P / 'experiment_plan.json', dict(
        specs=specs, input_dependencies=deps['files'], implementation=impl,
        snapshot_sha256=digest(physical.P / 'snapshot.json'),
        parent_research_account_snapshot=str(parent.relative_to(ROOT)),
        new_model_fits=0, new_holdout_access=False, failed_accounts_dropped=False,
        declared_before_new_account_outcomes=True))
    write_json(BASE / 'active_snapshot.json', dict(path=str(physical.P)))
    physical.portfolio_weights = portfolio_weights
    load_raw_context()
    lock = (physical.P / '.account_writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    print('Forest training-pool/target objective study', len(specs), physical.P, flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        futures = {pool.submit(one, s): s for s in specs}
        for future in as_completed(futures):
            spec = futures[future]
            try:
                row = future.result()
            except Exception as error:
                row = dict(id=spec['id'], status='WORKER_FAILED_RETAINED', error=repr(error))
            results.append(row)
            write_json(physical.P / 'status.json', dict(planned=len(specs), finished=len(results), results=results))
            print('Finished', len(results), '/', len(specs), row['id'], row['status'], flush=True)
    if any(r['status'] != 'AUDITED' for r in results):
        raise RuntimeError('Retained failures need review; do not publish partial performance')
    for name, sha in impl.items():
        assert digest(ROOT / name) == sha
    print('All research accounts independently audited; no new holdout evaluation', flush=True)


if __name__ == '__main__':
    main()
