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
import inspect

os.environ['PAIRED_RESEARCH_CONFIG'] = 'config/end_to_end_v60.yaml'
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.convex_risk_weights import risk_weights
from quant_research.actual_inventory_cost import inventory_specs
from quant_research.liquidity_impact_weights import impact_weights,lagged_tail_amount
from quant_research.research_boundary import require_sealed_research_policy, assert_research_dates
from quant_research.research_review import digest, freeze_plan, verify_cached_bundle
from fit_rich_factor_study import write_json
from replay_strategy_v63 import setup as setup_parent, physical as parent_engine, verify_execution_inputs
import replay_strategy_engine_v69 as physical
from quant_research.actual_inventory_cost import reference_quantity
from run_strategy_study_v62 import checked_forecasts
from strategy_signals_v63 import features, market_sigma
from audit_strategy_account_v63 import audit, load_raw_context

BASE = ROOT / 'data/processed/a_share_liquidity_impact_v72'
CONFIG = ROOT / 'config/liquidity_impact_v72.yaml'
SPEC = None
DIAGNOSTICS = []
HISTORY = {}


HISTORY_SOURCES=['data/processed/a_share_audited_research_v60/market.parquet',
                 'data/processed/a_share_end_to_end_v60/open_windows/windows.parquet']


def planned_specs(cfg):
    specs=inventory_specs(cfg)
    for spec in specs:spec['id']=spec['id'].replace('actual69__','impact72__')
    return specs


def prepare_history():
    sources={n:digest(ROOT/n) for n in HISTORY_SOURCES}
    plan=dict(sources=sources,code_sha256=hashlib.sha256(inspect.getsource(lagged_tail_amount).encode()).hexdigest(),
              cutoff='2025-01-01',window=20,min_periods=5,current_bar_excluded=True)
    freeze_plan(BASE/'history_plan.json',plan)
    file=BASE/'liquidity_history.parquet'
    if not file.exists():
        pieces=[]
        for clock,source in zip(['close','open'],HISTORY_SOURCES):
            frame=pd.read_parquet(ROOT/source,columns=['security_id','trade_date','amount'])
            frame=frame.loc[pd.to_datetime(frame.trade_date).ge('2020-01-01')&pd.to_datetime(frame.trade_date).lt('2025-01-01')]
            history=lagged_tail_amount(frame);history['clock']=clock;pieces.append(history)
        pd.concat(pieces,ignore_index=True).to_parquet(file,index=False)
    history=pd.read_parquet(file);assert_research_dates(history.trade_date)
    assert (history.known_date.isna()|history.known_date.lt(history.trade_date)).all()
    for clock,g in history.groupby('clock'):
        HISTORY[clock]={pd.Timestamp(d).date():dict(zip(z.security_id,z.estimated_bar_amount)) for d,z in g.groupby('trade_date',sort=False)}
    freeze_plan(BASE/'history_acceptance.json',dict(rows=len(history),files={'liquidity_history.parquet':digest(file)},
        history_plan_sha256=digest(BASE/'history_plan.json'),strictly_lagged=True,holdout_accessed=False))

def setup():
    setup_parent()
    for name in ('PhysicalAccount', 'observed_bar', 'band', 'predictions_for'):
        setattr(physical, name, getattr(parent_engine, name))
    physical.P = parent_engine.P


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
    clock='open' if SPEC['label']=='open5d' else 'close'
    amounts=[];fallback=0
    for sid in selected:
        value=HISTORY[clock].get(execution,{}).get(sid,np.nan)
        if not np.isfinite(value):
            value=rows[sid].adv/48;fallback+=1
        if not np.isfinite(value) or value<0:raise ValueError('Missing known ADV liquidity fallback')
        amounts.append(max(10000.,float(value)))
    sigma=f['raw'][ix,f['names'].index('volatility_20d')]
    w, info = impact_weights([scores[s] for s in selected], beta, residual,
                          market_sigma(signal), prior,sigma,amounts,budget,
                          eta=SPEC['optimizer_impact_eta'],turnover_cost=SPEC['turnover_cost'],
                          beta_cap=SPEC['beta_cap'],name_cap=SPEC['stock_cap'])
    info.update(liquidity_fallback_fraction=fallback/len(selected),
                median_expected_bar_amount=float(np.median(amounts)))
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
    prepare_history()
    deps["files"].update({name:digest(ROOT/name) for name in HISTORY_SOURCES})
    assert_research_dates(physical.CTX['days'])
    impl = {name: digest(ROOT / name) for name in (
        'scripts/research_liquidity_impact_v72.py', 'src/quant_research/long_only_iteration.py',
        'src/quant_research/actual_inventory_cost.py', 'scripts/replay_strategy_engine_v69.py',
        'src/quant_research/liquidity_impact_weights.py',
        'config/liquidity_impact_v72.yaml')}
    snapshot = dict(parent_snapshot_sha256=digest(parent / 'snapshot.json'),
                    parent_input_dependencies_sha256=digest(parent / 'execution_input_dependencies.json'),
                    implementation=impl, forecasts=forecasts, holdout_accessed=False,
                    new_models_fitted=0, specs=specs,history_sha256=digest(BASE/"liquidity_history.parquet"))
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
    dest=physical.P/'inputs/liquidity_history.parquet'
    if not dest.exists():shutil.copy2(BASE/'liquidity_history.parquet',dest)
    assert digest(dest)==digest(BASE/'liquidity_history.parquet')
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
    print('Causal liquidity/convex impact study', len(specs), physical.P, flush=True)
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
