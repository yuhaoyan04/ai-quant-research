"""Read-only all-trial analysis; observed-period selection is not a new test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256
from quant_research.research_review import freeze_plan
from quant_research.account_audit_v77 import metrics
from quant_research.performance_attribution_v82 import hac_regression
from build_factors_v82 import save

B = ROOT / 'data/processed/a_share_strategy_development_v101'
S = ROOT / 'data/processed/a_share_final_evaluation_v88'
F = ROOT / 'data/processed/a_share_research_v82'
LABELS = ('close5d', 'open5d')


def register():
    freeze_plan(B / 'analysis_plan.json', dict(
        source_sha256=sha256(__file__), independent_test=False,
        goal='Both execution clocks net Sharpe >=1.5; actual mean gross after20 >=90%, positive CAGR, max drawdown<=20%.',
        promotion='In addition to development goal: five historical paired cuts, each clock median Sharpe improvement >=.02 and >=4/5 wins, median CAGR no worse, worst DD<=20%, every account gross>=90%.',
        baseline='Within-family original model; price rules use frozen CatBoost strategy. Overlapping cuts are sensitivity checks, not independent samples.',
        bootstrap=dict(block=20, draws=2000, seed=101, common_samples=True,
                       family='Every completed current development candidate/clock vs original CatBoost; centered one-sided maximum standardized paired mean return.'),
        limitations='Local multiplicity correction excludes earlier searches; selected intervals descriptive only. No post2025 labels fit model parameters.',
        original_result_preserved=True, no_execution_relaxation=True))


def family_control(row, historical):
    label, year = row.label, str(row.cut)[:4]
    if row.model_family == 'ridge':
        return historical.loc[(historical.source_cohort == 'conditional_ridge_v92_research') &
                              (historical.policy == 'ridge_control') & (historical.label == label) &
                              (historical.cut.str[:4] == year)]
    return historical.loc[(historical.source_cohort == 'conditional_domain_v91_research') &
                          (historical.policy == 'control') & (historical.label == label) &
                          (historical.cut.str[:4] == year)]


def common_bootstrap(delta, ix):
    # Keep memory O(draws*candidates), not O(draws*sessions*candidates).
    out = np.empty((len(ix), delta.shape[1]))
    for first in range(0, len(ix), 25):
        out[first:first+25] = delta[ix[first:first+25]].mean(axis=1)
    return out


def main():
    register()
    collection = json.loads((B / 'collection/collection.json').read_text())
    require(not collection['errors'], 'Collector errors must be resolved before analysis')
    all_rows = pd.read_csv(B / 'collection/all_accounts.csv')
    require(all_rows.accounting_audited.all(), 'Some completed receipts lack current independent accounting audit')
    all_rows['cut'] = all_rows.cut.astype(str)
    # V89 is an explicitly superseded numerical attempt, not another current winner.
    current = all_rows.loc[all_rows.source_cohort != 'development_v89'].copy()
    current['group'] = current.source_cohort.str.replace('_research', '', regex=False).str.replace('_development', '', regex=False) + '::' + current.model_family + '::' + current.policy
    current.to_csv(B / 'all_trial_metrics.csv', index=False)
    historical = current.loc[current.stage == 'research'].copy()
    effects = []
    for row in historical.itertuples():
        ref = family_control(row, historical)
        require(len(ref) == 1, f'No unique family control: {row.id}')
        ref = ref.iloc[0]
        effects.append(dict(group=row.group, label=row.label, cut=row.cut, id=row.id,
                            sharpe=row.sharpe, cagr=row.cagr, max_drawdown=row.max_drawdown,
                            mean_gross=row.mean_gross, sharpe_gain=row.sharpe-ref.sharpe,
                            cagr_gain=row.cagr-ref.cagr, control_cagr=ref.cagr, control_id=ref.id))
    effects = pd.DataFrame(effects)
    effects.to_csv(B / 'paired_fold_effects.csv', index=False)
    summaries = []
    for (group, label), g in effects.groupby(['group', 'label']):
        five = len(g) == 5 and set(g.cut.str[:4]) == set(map(str, range(2020, 2025)))
        gate = bool(five and g.sharpe_gain.median() >= .02 and (g.sharpe_gain > 0).sum() >= 4
                    and g.cagr.median() >= g.control_cagr.median() and g.max_drawdown.max() <= .2 and g.mean_gross.min() >= .9)
        summaries.append(dict(group=group, label=label, cuts=len(g), five_cuts=five,
                              sharpe_median=g.sharpe.median(), sharpe_min=g.sharpe.min(), sharpe_max=g.sharpe.max(),
                              cagr_median=g.cagr.median(), worst_drawdown=g.max_drawdown.max(),
                              gross_min=g.mean_gross.min(), median_sharpe_gain=g.sharpe_gain.median(),
                              wins=int((g.sharpe_gain > 0).sum()), paired_gate=gate))
    summary = pd.DataFrame(summaries)
    summary.to_csv(B / 'paired_summary.csv', index=False)
    dev = current.loc[current.stage == 'development'].copy()
    require(not dev.folder.duplicated().any(), 'Duplicated development account')
    pairs = []
    for group, g in dev.groupby('group'):
        require(len(g) == 2 and set(g.label) == set(LABELS), f'Incomplete execution-clock pair: {group}')
        good = bool((g.mean_gross >= .9).all() and (g.cagr > 0).all() and (g.max_drawdown <= .2).all())
        h = summary.loc[summary.group == group]
        paired_pass = len(h) == 2 and set(h.label) == set(LABELS) and bool(h.paired_gate.all())
        pairs.append(dict(group=group, admissible=good, minimum_sharpe=g.sharpe.min(),
                          close5d_sharpe=float(g.loc[g.label == 'close5d', 'sharpe'].iloc[0]),
                          open5d_sharpe=float(g.loc[g.label == 'open5d', 'sharpe'].iloc[0]),
                          minimum_gross=g.mean_gross.min(), development_goal=bool(good and (g.sharpe >= 1.5).all()),
                          historical_gate=paired_pass))
    pairs = pd.DataFrame(pairs).sort_values(['admissible', 'minimum_sharpe', 'group'], ascending=[False, False, True])
    pairs['promotion_gate'] = pairs.development_goal & pairs.historical_gate
    pairs.to_csv(B / 'development_pairs.csv', index=False)
    eligible = pairs.loc[pairs.admissible]
    require(len(eligible), 'No feasible development comparator')
    best = eligible.iloc[0]
    benchmark = pd.read_parquet(S / 'benchmark/csi300_total_return.parquet')
    dates = pd.DatetimeIndex(benchmark.trade_date).as_unit('ns')
    market = benchmark.total_return.to_numpy()
    returns, navs, annual, attribution = {}, {}, [], []
    for row in dev.itertuples():
        n = pd.read_parquet(ROOT / row.folder / 'nav.parquet')
        require(pd.DatetimeIndex(n.trade_date).as_unit('ns').equals(dates), f'Date mismatch {row.id}')
        ret = n['return'].to_numpy()
        require(np.isfinite(ret).all(), 'Invalid NAV return')
        # Compute from dollar NAV independently of the ledger's daily-return column.
        independent = n.nav.to_numpy() / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1
        require(np.max(abs(independent-ret)) < 1e-10, 'Ledger returns inconsistent with NAV')
        returns[row.folder] = ret
        navs[row.folder] = n
        reg = hac_regression(ret, market, 20)
        attribution.append(dict(folder=row.folder, group=row.group, label=row.label,
                                beta=reg['beta'][0], alpha_annual=reg['alpha_annual_arithmetic'], alpha_hac_t=reg['alpha_t_hac']))
        for year, part in n.groupby(pd.to_datetime(n.trade_date).dt.year):
            first = int(part.index[0]); opening = 1e8 if first == 0 else float(n.nav.iloc[first-1])
            annual.append(dict(folder=row.folder, group=row.group, label=row.label, year=int(year),
                               start=str(part.trade_date.iloc[0])[:10], end=str(part.trade_date.iloc[-1])[:10],
                               total_return=float(part.nav.iloc[-1]/opening-1), **metrics(part.nav, part.trade_date, initial=opening)))
    pd.DataFrame(annual).to_csv(B / 'annual_results.csv', index=False)
    pd.DataFrame(attribution).to_csv(B / 'attribution.csv', index=False)
    count = len(dates); rng = np.random.default_rng(101)
    ix = np.array([((rng.integers(0, count, int(np.ceil(count/20)))[:, None] + np.arange(20)) % count).ravel()[:count] for _ in range(2000)])
    controls = {label: dev.loc[(dev.source_cohort == 'sealed_v88') & (dev.label == label)].iloc[0].folder for label in LABELS}
    candidates = dev.loc[dev.source_cohort != 'sealed_v88']
    delta = np.column_stack([returns[r.folder]-returns[controls[r.label]] for r in candidates.itertuples()])
    boot = common_bootstrap(delta, ix); se = boot.std(0, ddof=1); mean = delta.mean(0)
    tstat = np.divide(mean, se, out=np.zeros_like(mean), where=se > 1e-15)
    null = np.divide(boot-mean, se, out=np.zeros_like(boot), where=se > 1e-15)
    maxnull = null.max(1)
    tests = pd.DataFrame(dict(folder=candidates.folder.to_numpy(), paired_daily_mean=mean, block_se=se,
                              statistic=tstat, local_family_max_p=[(1+np.count_nonzero(maxnull >= t))/2001 for t in tstat]))
    tests.to_csv(B / 'local_family_comparisons.csv', index=False)
    intervals, costs = [], []
    selected = dev.loc[dev.group == best.group]
    for row in selected.itertuples():
        rr = returns[row.folder][ix]; sh = np.sqrt(252)*rr.mean(1)/rr.std(1, ddof=1)
        mm = market[ix]; centered_market = mm-mm.mean(1)[:, None]
        beta = np.sum((rr-rr.mean(1)[:, None])*centered_market, axis=1)/np.sum(centered_market**2, axis=1)
        alpha = 252*(rr.mean(1)-beta*mm.mean(1))
        intervals.append(dict(folder=row.folder, label=row.label, sharpe_low=np.quantile(sh, .025), sharpe_high=np.quantile(sh, .975),
                              alpha_low=np.quantile(alpha, .025), alpha_high=np.quantile(alpha, .975), selection_adjusted=False))
        n = navs[row.folder]
        # Frozen realized order path; no counterfactual change in holdings/order feasibility.
        for kind, nav in [('net', n.nav), ('same_trades_fees_added_to_cash', n.nav+n.fees.cumsum()),
                          ('same_trades_fees_slip_added_to_cash', n.nav+n.fees.cumsum()+n.slippage.cumsum())]:
            costs.append(dict(folder=row.folder, label=row.label, convention=kind, **metrics(nav, n.trade_date)))
    pd.DataFrame(intervals).to_csv(B / 'selected_uncertainty.csv', index=False)
    pd.DataFrame(costs).to_csv(B / 'fixed_path_cost_attribution.csv', index=False)
    chosen = pairs.loc[pairs.promotion_gate]
    save(B / 'decision.json', dict(
        best_observed_admissible_group=best.group, best_minimum_sharpe=float(best.minimum_sharpe),
        development_goal_reached=bool(pairs.development_goal.any()), promotion_passed=bool(len(chosen)),
        promoted_group=None if not len(chosen) else chosen.iloc[0].group,
        original_reference_unchanged=True, independent_test=False, production_approved=False,
        current_completed_accounts=len(current), development_accounts=len(dev), local_family_tests=len(candidates),
        status='OBSERVED_DEVELOPMENT_TARGET_MET_REQUIRES_UNSEEN_CONFIRMATION' if len(chosen) else 'RESEARCH_GOAL_NOT_YET_VALIDATED'))
    save(B / 'analysis_acceptance.json', dict(status='PASS', source_sha256=sha256(__file__),
        collection_sha256=sha256(B / 'collection/collection.json'), current_completed_accounts=len(current),
        independent_confirmation=False, truncated_attempt_performance_used=False))
    print(json.dumps(json.loads((B / 'decision.json').read_text()), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--register-only', action='store_true'); a = p.parse_args()
    register() if a.register_only else main()
