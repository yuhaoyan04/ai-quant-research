"""Run the A-share style pool and portfolio-weight comparison."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from index_build.replication import attach_capital
from index_build.sources import capital_archive, digest, load_benchmarks, load_market
from index_build.style import POOLS, attach_returns, backtest, enabled_methods, enabled_pools, load_factors, quarterly_schedule, select_pools

POOL_LABELS = dict(zip(POOLS, ('Size', 'Momentum', 'Size + momentum'), strict=True))
METHOD_LABELS = {'cap': 'Market cap', 'equal': 'Equal weight', 'price': 'Price weight',
                 'optimized': 'Low volatility', 'max_return': 'Max return'}
COLORS = {'cap': '#19678c', 'equal': '#d36428', 'price': '#80742a', 'optimized': '#8e4d9b', 'max_return': '#18846d'}


def net_returns(frame, bps):
    return (1 + frame['gross_return']) * (1 - bps / 10_000 * frame['gross_turnover']) - 1


def performance(series, benchmark=None):
    nav = (1 + series).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    years = len(series) / 252
    vol = series.std() * np.sqrt(252)
    cagr = nav.iloc[-1] ** (1 / years) - 1
    max_drawdown = drawdown.min()
    values = {
        'observations': len(series), 'cumulative_return': nav.iloc[-1] - 1,
        'cagr': cagr, 'annual_volatility': vol,
        'zero_rf_sharpe': series.mean() * 252 / vol if vol > 0 else np.nan,
        'max_drawdown': max_drawdown, 'calmar': cagr / abs(max_drawdown) if max_drawdown < 0 else np.nan,
    }
    if benchmark is not None:
        active = series - benchmark
        te = active.std() * np.sqrt(252)
        annual_active = active.mean() * 252
        benchmark_cagr = (1 + benchmark).prod() ** (1 / years) - 1
        values.update(annual_active_return=annual_active, cagr_excess=cagr - benchmark_cagr,
                      annual_tracking_error=te, annual_information_ratio=annual_active / te if te > 0 else np.nan)
    return values


def evaluate(daily, index_returns, cfg, weights):
    daily = daily.join(index_returns.rename('benchmark_return'), on='trade_date', validate='many_to_one')
    if daily['benchmark_return'].isna().any():
        raise ValueError('Benchmark does not cover all evaluated sessions')
    daily['net_return'] = net_returns(daily, cfg['cost_bps'])
    daily['stress_net_return'] = net_returns(daily, cfg['stress_cost_bps'])
    daily['active_return'] = daily['net_return'] - daily['benchmark_return']
    metrics, yearly = [], []
    split = pd.Timestamp(cfg['comparison_start'])
    windows = [('full', daily), ('earlier', daily.loc[daily['trade_date'].lt(split)]),
               ('later', daily.loc[daily['trade_date'].ge(split)])]
    for period, sample in windows:
        benchmark = sample.drop_duplicates('trade_date')['benchmark_return']
        metrics.append({'period': period, 'pool': 'benchmark', 'method': 'H00852', **performance(benchmark)})
        for (pool, method), group in sample.groupby(['pool', 'method'], sort=False):
            held = weights.loc[weights['pool'].eq(pool) & weights['method'].eq(method)
                               & weights['trade_date'].between(group['trade_date'].min(), group['trade_date'].max())]
            top = held.groupby('trade_date')['weight_after_trade'].apply(lambda w: w.nlargest(10).sum())
            metrics.append({
                'period': period, 'pool': pool, 'method': method,
                **performance(group['net_return'], group['benchmark_return']),
                'gross_cagr': performance(group['gross_return'])['cagr'],
                'stress_cost_cagr': performance(group['stress_net_return'])['cagr'],
                'annual_one_way_turnover': group['gross_turnover'].sum() / 2 * 252 / len(group),
                'mean_top10_weight_after_rebalance': top.mean(),
                'mean_cash_weight': group['cash_weight'].mean(),
                'max_unverified_weight': group['unverified_weight'].max(),
            })
    for (pool, method, year), group in daily.groupby(['pool', 'method', daily['trade_date'].dt.year], sort=False):
        yearly.append({'year': year, 'pool': pool, 'method': method,
                       'gross_return': (1 + group['gross_return']).prod() - 1,
                       'net_return': (1 + group['net_return']).prod() - 1,
                       'benchmark_return': (1 + group['benchmark_return']).prod() - 1,
                       'one_way_turnover': group['gross_turnover'].sum() / 2,
                       **performance(group['net_return'], group['benchmark_return'])})
    return daily, pd.DataFrame(metrics), pd.DataFrame(yearly)


def summarize_rebalance_risk(weights, daily):
    optimized = weights.loc[weights['target_estimated_annual_volatility'].notna()]
    summary = optimized.groupby(['trade_date', 'pool', 'method'], as_index=False).agg(
        estimated_annual_volatility=('target_estimated_annual_volatility', 'first'),
        annual_volatility_limit=('target_annual_volatility_limit', 'first'),
        expected_annual_return=('target_expected_annual_return', 'first'),
        max_target_weight=('target_weight', 'max'),
        positive_target_count=('target_weight', lambda weights: weights.gt(1e-10).sum()),
        optimizer_iterations=('optimizer_iterations', 'first'),
        optimizer_residual=('optimizer_residual', 'first'),
    ).rename(columns={'trade_date': 'effective_date'})
    realized = pd.merge_asof(daily.sort_values('trade_date'), summary.sort_values('effective_date'),
                             left_on='trade_date', right_on='effective_date', by=['pool', 'method'],
                             allow_exact_matches=False)
    hold = realized.groupby(['effective_date', 'pool', 'method'])['gross_return'].agg(
        held_sessions='size', realized_annual_volatility='std',
    )
    hold['realized_annual_volatility'] *= np.sqrt(252)
    return summary.merge(hold.reset_index(), how='left', validate='one_to_one')


def audit_risk_forecasts(market, weights, risk, sessions, cfg):
    selected = weights.loc[weights['method'].eq('max_return') & weights['target_weight'].gt(0)]
    realized = risk.loc[risk['method'].eq('max_return')].set_index(['effective_date', 'pool'])
    subset = market.loc[market['security_id'].isin(selected['security_id'])].set_index(['trade_date', 'security_id'])
    returns = subset['stock_return'].mask(subset['unverified']).unstack().reindex(sessions)
    rows = []
    for (effective, pool), frame in selected.groupby(['trade_date', 'pool']):
        idx = sessions.get_loc(effective)
        allocation = frame['target_weight'].to_numpy()
        actual = realized.loc[(effective, pool), 'realized_annual_volatility']
        if not np.isfinite(actual):
            continue
        for window in cfg['risk_audit_windows']:
            if idx < window:
                raise ValueError(f'Insufficient risk forecast audit history on {effective.date()}')
            data = returns.iloc[idx - window:idx].reindex(columns=frame['security_id']).to_numpy()
            coverage = np.isfinite(data).mean(axis=0) @ allocation
            data = np.nan_to_num(data, nan=0)
            portfolio_variance = np.var(data @ allocation, ddof=1) * 252
            diagonal_variance = np.var(data, axis=0, ddof=1) @ (allocation ** 2) * 252
            for shrinkage in cfg['risk_audit_shrinkages']:
                estimate = np.sqrt((1 - shrinkage) * portfolio_variance + shrinkage * diagonal_variance)
                rows.append((effective, pool, window, shrinkage, estimate, actual, coverage))
    audit = pd.DataFrame(rows, columns=['effective_date', 'pool', 'window', 'shrinkage',
                                      'estimated_annual_volatility', 'realized_annual_volatility', 'weighted_coverage'])
    audit['error'] = audit['estimated_annual_volatility'] - audit['realized_annual_volatility']
    audit['absolute_error'] = audit['error'].abs()
    audit['underestimate'] = audit['error'].lt(0)
    summary = audit.groupby(['window', 'shrinkage'], as_index=False).agg(
        observations=('error', 'size'), mean_estimated_volatility=('estimated_annual_volatility', 'mean'),
        mean_realized_volatility=('realized_annual_volatility', 'mean'), mean_error=('error', 'mean'),
        mean_absolute_error=('absolute_error', 'mean'), underestimation_rate=('underestimate', 'mean'),
        mean_weighted_coverage=('weighted_coverage', 'mean'), min_weighted_coverage=('weighted_coverage', 'min'),
    )
    return audit, summary


def plot(daily, anchor, output, pool_names, methods):
    figure = Figure(figsize=(13, 3.3 * len(pool_names)), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(pool_names), 2, sharex=True)
    for pool, (growth, drawdown) in zip(pool_names, axes, strict=True):
        rows = daily.loc[daily['pool'].eq(pool)]
        benchmark = rows.drop_duplicates('trade_date').set_index('trade_date')['benchmark_return']
        curves = [('CSI 1000 TRI', benchmark, '#333b45', '--')]
        for method in methods:
            series = rows.loc[rows['method'].eq(method)].set_index('trade_date')['net_return']
            curves.append((METHOD_LABELS[method], series, COLORS[method], '-'))
        for label, series, color, linestyle in curves:
            nav = pd.concat([pd.Series([1.0], index=[anchor]), (1 + series).cumprod()])
            growth.plot(nav.index, nav - 1, label=label, color=color, linestyle=linestyle, linewidth=1.2)
            drawdown.plot(nav.index, nav / nav.cummax() - 1, color=color, linestyle=linestyle, linewidth=1.2)
        growth.set_title(f'{POOL_LABELS[pool]} | cumulative return', loc='left', fontweight='bold')
        drawdown.set_title(f'{POOL_LABELS[pool]} | drawdown', loc='left', fontweight='bold')
        for axis in (growth, drawdown):
            axis.grid(axis='y', alpha=.22)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(ncol=3, frameon=False, fontsize=9)
    figure.suptitle('A-share style portfolios | net total returns', fontsize=15, fontweight='bold')
    figure.savefig(output, dpi=150)


def validate_settings(cfg):
    if not pd.Timestamp(cfg['start']) < pd.Timestamp(cfg['comparison_start']) < pd.Timestamp(cfg['end']):
        raise ValueError('Comparison cut must be inside the evaluation period')
    if not 1 <= cfg['universe_rank_min'] <= cfg['universe_rank_max'] or cfg['members'] < 2:
        raise ValueError('Invalid size band or basket size')
    scope = cfg.get('pool_scope', 'shared')
    if scope not in ('shared', 'independent'):
        raise ValueError('Unknown pool scope')
    fractions = ['liquidity_fraction', 'momentum_weight', 'min_risk_coverage', 'covariance_shrinkage']
    if scope == 'shared':
        fractions.append('blend_size_weight')
    for key in fractions:
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f'{key} must be a fraction between zero and one')
    penalty_key = 'cap_weight_penalty' if 'cap_weight_penalty' in cfg else 'equal_weight_penalty'
    if (not 1 / cfg['members'] <= cfg['max_weight'] <= 1 or cfg['risk_sessions'] < 2
            or cfg[penalty_key] <= 0 or cfg['turnover_penalty'] < 0):
        raise ValueError('Infeasible portfolio optimization settings')
    if not 0 <= cfg['cost_bps'] <= cfg['stress_cost_bps'] < 5_000:
        raise ValueError('Invalid cost assumptions')
    if 'max_return_volatility_ratio' in cfg:
        ratio = cfg['max_return_volatility_ratio']
        if not np.isfinite(ratio) or ratio <= 0 or not 0 <= cfg['expected_return_winsor_tail'] < .5:
            raise ValueError('Invalid maximum-return volatility budget or winsorization fraction')
    if 'risk_audit_windows' in cfg:
        if ('max_return_volatility_ratio' not in cfg or not cfg['risk_audit_windows']
                or not all(isinstance(window, int) and window >= 2 for window in cfg['risk_audit_windows'])
                or not cfg['risk_audit_shrinkages'] or not all(0 <= x <= 1 for x in cfg['risk_audit_shrinkages'])):
            raise ValueError('Invalid risk forecast audit settings')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config/style_v4.yaml'))
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_rebuilt_v1'))
    parser.add_argument('--factors', type=Path, default=Path('../../A-Share/data/processed/daily_factors_v5'))
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--output', type=Path, help='defaults to reports/<config stem>')
    args = parser.parse_args()
    args.output = args.output or Path('reports') / args.config.stem
    if args.output.exists():
        parser.error('choose a new output directory')
    cfg = yaml.safe_load(args.config.read_bytes())
    validate_settings(cfg)
    start, end = pd.Timestamp(cfg['start']), pd.Timestamp(cfg['end'])
    records, capital_source = capital_archive(args.cache)
    print('Loading A-share adjusted daily bars and capital changes', flush=True)
    market, stock_hash = load_market(args.stocks, start.year - 2, end)
    market = attach_returns(attach_capital(market, records))
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    if end not in sessions:
        parser.error('end must be a covered trading session')
    schedule = quarterly_schedule(sessions, start, end)
    anchor = schedule[0][0]
    official, benchmark_sources = load_benchmarks(args.cache, anchor, end, indices=('000852',))
    index_returns = official['H00852'].reindex(sessions[sessions >= anchor]).pct_change(fill_method=None)
    factors, factor_hash = load_factors(args.factors, [signal for signal, _ in schedule], stock_hash)
    pools, universe = select_pools(market, factors, sessions, schedule, cfg)
    methods = enabled_methods(cfg)
    pool_names = enabled_pools(cfg)
    print(f'Running {len(pool_names) * len(methods)} portfolio paths and comparing against H00852', flush=True)
    daily, weights = backtest(market, pools, sessions, anchor, end, cfg)
    daily, metrics, yearly = evaluate(daily, index_returns, cfg, weights)
    risk = summarize_rebalance_risk(weights, daily)
    if 'risk_audit_windows' in cfg:
        risk_audit, risk_audit_summary = audit_risk_forecasts(market, weights, risk, sessions, cfg)

    manifest = {'settings': cfg, 'settings_sha256': digest(args.config), 'anchor': str(anchor.date()),
                'stock_manifest_sha256': stock_hash, 'factor_manifest_sha256': factor_hash,
                'capital': capital_source, 'benchmark': benchmark_sources['H00852'], 'rebalances': len(schedule),
                'methods': list(methods), 'pools': list(pool_names)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.style-', dir=args.output.parent) as temp:
        stage = Path(temp)
        daily.to_parquet(stage / 'daily.parquet', index=False, compression='zstd')
        pools.to_parquet(stage / 'pools.parquet', index=False, compression='zstd')
        weights.to_parquet(stage / 'weights.parquet', index=False, compression='zstd')
        metrics.to_csv(stage / 'metrics.csv', index=False)
        yearly.to_csv(stage / 'yearly.csv', index=False)
        risk.to_csv(stage / 'rebalance_risk.csv', index=False)
        if 'risk_audit_windows' in cfg:
            risk_audit.to_csv(stage / 'risk_forecasts.csv', index=False)
            risk_audit_summary.to_csv(stage / 'risk_forecast_summary.csv', index=False)
        universe.to_csv(stage / 'universe_audit.csv', index=False)
        plot(daily, anchor, stage / 'comparison.png', pool_names, methods)
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        args.output.mkdir()
        try:
            for path in sorted(stage.iterdir(), key=lambda p: p.name == 'manifest.json'):
                shutil.copyfile(path, args.output / path.name)
        except BaseException:
            shutil.rmtree(args.output)
            raise
    print(metrics.loc[metrics['period'].eq('full'), ['pool', 'method', 'cagr', 'annual_volatility', 'zero_rf_sharpe',
                                                     'calmar', 'annual_active_return', 'annual_tracking_error',
                                                     'annual_information_ratio']].to_string(index=False))
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
