"""Reconcile the published conditional research tables without private stock-level data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_paths import INDEX


def main():
    baseline = INDEX / 'enhancement/analysis/csi1000-retrospective-v1'
    study = INDEX / 'enhancement/analysis/csi1000-retrospective-enhancement-v6'
    for folder in (baseline, study):
        summary = json.loads((folder / 'summary.json').read_text(),
                             parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        if summary['formal_trading_admission']:
            raise ValueError('Retrospective results must not promote historical trading admission')
    old = pd.read_csv(baseline / 'daily.csv')
    table = pd.read_csv(baseline / 'metrics.csv')
    for variant, rows in old.groupby('variant'):
        if len(rows) != 2934 or rows.trade_date.duplicated().any() or rows.total_active.count() != 2933:
            raise ValueError('The full baseline calendar has gaps or duplicate sessions')
        for basis in ('price', 'total'):
            expected = table.loc[table.variant.eq(variant) & table.basis.eq(basis), 'annual_tracking_error'].item()
            if not np.isclose(rows[f'{basis}_active'].std()*np.sqrt(252), expected, rtol=1e-12):
                raise ValueError('Baseline tracking error differs from daily returns')
    paired = old.pivot(index='trade_date', columns='variant', values='total_return')
    outside = ~paired.index.to_series().between('2022-06-13', '2022-06-30')
    if not np.allclose(paired.loc[outside].iloc[1:, 0], paired.loc[outside].iloc[1:, 1], rtol=0, atol=1e-12):
        raise ValueError('The event repair unexpectedly changed unrelated daily returns')
    daily = pd.read_csv(study / 'daily.csv')
    coverage = pd.read_csv(study / 'input_coverage.csv')
    if (not coverage.signal_date.lt(coverage.trade_date).all()
            or not coverage.risk_date.lt(coverage.trade_date).all()
            or not coverage.maximum_exposure_date.lt(coverage.risk_date).all()):
        raise ValueError('A research input is not strictly before the decision date')
    audit = pd.read_csv(study / 'rebalance.csv')
    if (not audit.groupby('strategy').size().eq(257).all()
            or audit.predicted_te.max() > .008+1e-7 or audit.target_active_share.max() > .05+1e-7):
        raise ValueError('The research schedule or target risk budget differs from its protocol')
    if daily.trade_date.nunique() != 1212 or daily.missing_weight.max() != 0 or daily.cash_cny.min() < 0:
        raise ValueError('The simulated account lacks a complete verified mark calendar or cash')
    previous = daily.groupby('strategy').nav.shift().fillna(1e9)
    fees = daily[['commission_cny', 'stamp_cny', 'transfer_cny', 'half_spread_cny', 'impact_cny']].sum(axis=1)
    residual = daily.nav-previous-daily.overnight_pnl_cny-daily.intraday_pnl_cny+fees
    if residual.abs().max() > 1e-5:
        raise ValueError('Cash and daily P&L do not reconcile')
    for daily_file, metrics_file, control in [('daily.csv', 'metrics.csv', 'passive_weekly'),
        ('cost_stress_daily.csv', 'cost_stress_metrics.csv', 'passive_weekly'),
        ('daily.csv', 'official_comparison.csv', 'official_total_return')]:
        rows = pd.read_csv(study / daily_file)
        wide = rows.pivot(index='trade_date', columns='strategy', values='net_return')
        if control == 'official_total_return':
            wide[control] = rows.groupby('trade_date').official_return.first()
        for metric in pd.read_csv(study / metrics_file).itertuples(index=False):
            sample = wide.loc[metric.first:metric.last]
            r, b = sample[metric.strategy], sample[control]
            excess = r-b
            te = excess.std()*np.sqrt(252)
            geo = np.expm1(252*(np.log1p(r)-np.log1p(b)).mean())
            if (len(sample) != metric.days or sample.isna().any(axis=None)
                    or not np.isclose(te, metric.tracking_error, atol=1e-13)
                    or not np.isclose(geo, metric.geometric_net_excess, atol=1e-13)
                    or te > 1e-14 and not np.isclose(252*excess.mean()/te, metric.active_sharpe, atol=1e-10)):
                raise ValueError(f'Published research metrics disagree: {metric.strategy} {metric.window}')
    print('Retrospective baseline, lagged inputs, constraints, matched metrics and account P&L verified')


if __name__ == '__main__':
    main()
