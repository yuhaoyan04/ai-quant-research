"""Accept every predeclared account before paired research-only comparisons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from research_liquidity_impact_v72 import planned_specs
from quant_research.long_signal_ablation import signal_gate as compatible_gate


def signal_gate(frame,cfg,original):
    compatible=frame.copy()
    compatible['id']=compatible.id.str.replace('impact72__','signal70__',regex=False)
    return compatible_gate(compatible,cfg,original)

from quant_research.research_boundary import assert_research_dates
from quant_research.research_review import digest, verify_cached_bundle, freeze_plan
from fit_rich_factor_study import write_json
from analyze_framework_review_v35 import metrics, paired_interval
from analyze_strategy_v63 import load_benchmarks, risk_attribution

BASE = ROOT / 'data/processed/a_share_liquidity_impact_v72'
CONFIG = ROOT / 'config/liquidity_impact_v72.yaml'


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    specs = planned_specs(cfg)
    snapshot = Path(json.loads((BASE / 'active_snapshot.json').read_text())['path'])
    plan = json.loads((snapshot / 'experiment_plan.json').read_text())
    assert plan['specs'] == specs and plan['new_model_fits'] == 0 and not plan['new_holdout_access']
    status = json.loads((snapshot / 'status.json').read_text())
    assert status['finished'] == len(specs) == status['planned']
    assert all(r['status'] == 'AUDITED' for r in status['results'])
    for name, sha in plan['implementation'].items():
        assert digest(ROOT / name) == sha
    freeze_plan(snapshot / 'analysis_plan.json', dict(
        source_sha256=digest(__file__), protocol_sha256=digest(CONFIG),
        bootstrap=dict(block=20, draws=1000, seed=42, primary_cut='2020-01-01',
                       descriptive_only=True, selection_adjusted=False),
        new_holdout_access=False))
    history=pd.read_parquet(snapshot/'inputs/liquidity_history.parquet')
    assert_research_dates(history.trade_date)
    assert (history.known_date.isna()|history.known_date.lt(history.trade_date)).all()
    history_acceptance=json.loads((BASE/'history_acceptance.json').read_text())
    assert history_acceptance['strictly_lagged'] and not history_acceptance['holdout_accessed']
    assert digest(BASE/'liquidity_history.parquet')==history_acceptance['files']['liquidity_history.parquet']
    load_benchmarks()
    rows, calendars, receipts, controls, navs = [], [], [], [], {}
    parent = Path(json.loads((ROOT/'data/processed/a_share_actual_inventory_v69/active_snapshot.json').read_text())['path'])
    original_accounts=pd.read_csv(parent/'analysis/accounts.csv')
    original=original_accounts.loc[original_accounts.variant.eq('control')]
    parent_acceptance=json.loads((parent/'analysis/acceptance.json').read_text())
    assert parent_acceptance['accounts']==70 and parent_acceptance['all_audited']
    assert digest(parent/'analysis/accounts.csv')==parent_acceptance['files']['accounts.csv']
    for spec in specs:
        folder = snapshot / 'accounts' / spec['id']
        receipt = json.loads((folder / 'receipt.json').read_text())
        verify_cached_bundle(folder, receipt)
        assert receipt['source_sha256'] == digest(ROOT/'scripts/replay_strategy_engine_v69.py')
        assert receipt['spec'] == spec and receipt['snapshot_sha256'] == digest(snapshot / 'snapshot.json')
        assert receipt['portfolio_source_sha256'] == plan['implementation']['scripts/research_liquidity_impact_v72.py']
        accepted = json.loads((folder / 'physical_accounting_acceptance.json').read_text())
        assert accepted['receipt_sha256'] == digest(folder / 'receipt.json')
        assert accepted['source_sha256'] == digest(ROOT / 'scripts/audit_strategy_account_v63.py')
        assert accepted['status'] == 'PASSED_WORKING_PHYSICAL_ACCOUNTING'
        n = pd.read_parquet(folder / 'nav.parquet')
        pos = pd.read_parquet(folder / 'positions.parquet')
        assert_research_dates(n.trade_date)
        assert_research_dates(pos.trade_date)
        assert pos.shares.ge(0).all() and n.short_weight.eq(0).all()
        assert n.borrow_fee.eq(0).all() and n.margin_deficit.le(.02).all()
        stat = metrics(n['return'], (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days)
        for name in stat:
            np.testing.assert_allclose(stat[name], receipt['result'][name], atol=1e-10, rtol=0)
        diag = pd.read_parquet(folder / 'portfolio_diagnostics.parquet')
        assert len(diag) == len(n) - 1 and (diag.feature_date < diag.execution_date).all()
        assert (diag.portfolio_beta <= diag.enforced_beta_cap + 1e-7).all()
        assert diag.kkt_free_max_error.le(1e-7).all()
        np.testing.assert_allclose(diag.sum_weight, 1, atol=1e-8, rtol=0)
        prior = n.nav.shift().fillna(1e8)
        held = pos.loc[pos.shares.gt(0)].copy()
        byday = held.groupby('trade_date')
        counts = byday.security_id.nunique().reindex(n.trade_date, fill_value=0)
        held['equity_weight'] = held.value / held.trade_date.map(byday.value.sum())
        effective = 1 / held.assign(sq=held.equity_weight**2).groupby('trade_date').sq.sum()
        row = dict(receipt['result'], audited=True, **risk_attribution(n),
                   annual_fee_drag=float((n.fees / prior).mean() * 252),
                   annual_slippage_drag=float((n.slippage / prior).mean() * 252),
                   actual_names_median=float(counts.iloc[20:].median()),
                   effective_names_median=float(effective.reindex(n.trade_date).iloc[20:].median()),
                   optimizer_names_median=float(diag.positive_names.median()),
                   beta_cap_relaxed_fraction=float(diag.beta_cap_relaxed.mean()),
                   target_reference_gap_median=float(diag.target_reference_gap_l1.median()),
                   negative_reference_fraction=float(diag.negative_reference_names.gt(0).mean()),
                   liquidity_fallback_fraction=float(diag.liquidity_fallback_fraction.mean()),
                   expected_impact_cost_mean=float(diag.expected_impact_cost.mean()))
        rows.append(row)
        navs[spec['id']] = n
        for year, g in n.groupby(pd.to_datetime(n.trade_date).dt.year):
            wealth = float(np.prod(1 + g['return'].to_numpy()))
            calendars.append(dict(id=spec['id'], variant=spec['variant'], label=spec['label'],
                                  cut=spec['cut'], year=int(year), total_return=wealth - 1))
        if spec['variant'] in {'control','model_control'}:
            if spec['variant']=='control':
                old_id = f"actual69__{spec['label']}__{spec['cut'][:4]}__actual_net"
                old_folder=parent/'accounts'/old_id
            else:
                model_parent=Path(json.loads((ROOT/'data/processed/a_share_long_signal_v70/active_snapshot.json').read_text())['path'])
                old_id=f"signal70__{spec['label']}__{spec['cut'][:4]}__model_only"
                old_folder=model_parent/'accounts'/old_id
            old = pd.read_parquet(old_folder / 'nav.parquet')
            assert n.trade_date.equals(old.trade_date)
            cols = ['nav', 'cash', 'return', 'fees', 'turnover', 'slippage']
            np.testing.assert_allclose(n[cols], old[cols], atol=1e-8, rtol=0)
            controls.append(dict(id=spec['id'], parent_id=old_id,
                                 max_abs_nav_error=float(np.max(abs(n.nav - old.nav)))))
        receipts.append(dict(id=spec['id'], receipt_sha256=digest(folder / 'receipt.json'),
                             audit_sha256=digest(folder / 'physical_accounting_acceptance.json'),
                             files=receipt['files']))
    frame = pd.DataFrame(rows)
    gate = signal_gate(frame, cfg, original)
    nominated = [v for v in cfg['variants'] if v != 'control' and
                 all(r['passed'] for r in gate if r['variant'] == v)]
    summaries = []
    metrics_to_report = ['sharpe', 'cagr', 'calmar', 'max_drawdown', 'annual_turnover',
                         'mean_long', 'annual_fee_drag', 'annual_slippage_drag',
                         'actual_names_median', 'effective_names_median', 'market_beta',
                         'small_large_beta', 'beta_cap_relaxed_fraction',
                         'target_reference_gap_median','negative_reference_fraction','liquidity_fallback_fraction','expected_impact_cost_mean']
    for (label, variant), g in frame.groupby(['label', 'variant']):
        row = dict(label=label, variant=variant, folds=len(g))
        for m in metrics_to_report:
            a = g[m].to_numpy(float)
            assert np.isfinite(a).all()
            row.update({m+'_median':float(np.median(a)), m+'_min':float(a.min()), m+'_max':float(a.max())})
        summaries.append(row)
    pairs = []
    for spec in specs:
        if spec['variant'] == 'control': continue
        reference=cfg['paired_reference'][spec['variant']]
        base_id = f"impact72__{spec['label']}__{spec['cut'][:4]}__{reference}"
        n, control = navs[spec['id']], navs[base_id]
        assert n.trade_date.equals(control.trade_date)
        a, b = frame.set_index('id').loc[[spec['id'], base_id]].to_dict('records')
        row = dict(id=spec['id'], label=spec['label'], variant=spec['variant'], cut=spec['cut'],reference=reference)
        for m in metrics_to_report:
            row[m+'_delta'] = a[m] - b[m]
        if spec['cut'] == '2020-01-01':
            lo, hi = paired_interval(n['return'], control['return'], 20, 1000, 42)
            row.update(sharpe_delta_block95_low=lo, sharpe_delta_block95_high=hi)
        pairs.append(row)
    out = snapshot / 'analysis'; out.mkdir(exist_ok=True)
    frame.to_csv(out / 'accounts.csv', index=False)
    pd.DataFrame(summaries).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(pairs).to_csv(out / 'paired.csv', index=False)
    pd.DataFrame(calendars).to_csv(out / 'calendar_years.csv', index=False)
    write_json(out / 'gate.json', dict(per_label=gate, research_candidates=nominated,
                                     production_promoted=False, holdout_retested=False))
    freeze_plan(out / 'acceptance.json', dict(
        accounts=len(specs), all_audited=True, all_long_only=True,
        exact_control_checks=controls, max_control_nav_error=max(c['max_abs_nav_error'] for c in controls),
        holdout_accessed=False, new_fits=0,
        files={p.name:digest(p) for p in out.iterdir() if p.name != 'acceptance.json'},
        receipts=receipts, source_sha256=digest(__file__),
        parent_actual_inventory_acceptance_sha256=digest(parent/'analysis/acceptance.json'),
        plan_sha256=digest(snapshot / 'experiment_plan.json')))
    print(pd.DataFrame(summaries)[['label','variant','sharpe_median','sharpe_min','sharpe_max','annual_turnover_median']].to_string(index=False))
    print('Research candidates:', nominated, '; production unchanged')


if __name__ == '__main__':
    main()
