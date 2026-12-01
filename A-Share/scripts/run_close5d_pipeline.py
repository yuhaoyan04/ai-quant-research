"""Controlled research-only preprocessing, loss, and allocation ablations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import yaml
from xgboost import XGBRegressor

from quant_research.close1d_baselines import daily_slices, load_study, score_output
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks
from run_close5d_framework_matrix import stage, active_uncertainty
from run_close1d_research_replay import run as replay
from evaluate_close5d_framework import run as benchmarks
from stage_close1d_research_replay import load_json
from run_close5d_liquidity import daily_liquidity, weighted_median

CONFIG = ROOT / 'config/close5d_pipeline_v6.yaml'


def gaussian(values):
    n = len(values)
    return ndtri((rankdata(values, axis=0, method='average') - .5) / n)


def target_values(y, dates, mode):
    out = y.copy()
    for d in daily_slices(dates):
        a = y[d]
        if mode == 'zscore':
            out[d] = np.clip((a - a.mean()) / max(a.std(), 1e-12), -5, 5)
        elif mode == 'winsor':
            out[d] = np.clip(a, *np.quantile(a, [.01, .99]))
        elif mode == 'gaussian':
            out[d] = gaussian(a)
        elif mode != 'raw':
            raise ValueError(mode)
    return out


def fit(cfg, threads):
    output = ROOT / cfg['scores']
    if (output / 'manifest.json').exists():
        archived = yaml.safe_load((output/'training_config.yaml').read_text())
        if any(archived[key] != cfg[key] for key in ('inputs', 'variants', 'xgb', 'seed')):
            raise ValueError('Training settings changed. Use a new score output directory.')
        return
    output.mkdir(parents=True, exist_ok=True)
    (output/'training_config.yaml').write_text(CONFIG.read_text())
    base = yaml.safe_load((ROOT / cfg['inputs']).read_text())
    inputs = ROOT / base['prepared_research']
    receipt = load_json(inputs / 'manifest.json')
    assert receipt['config_sha256'] == sha256_file(ROOT / cfg['inputs'])
    assert not receipt['holdout_materialized'] and all(int(y) < 2025 for y in receipt['partitions'])
    predictions, training = {}, {}
    for kind in ('rankx', 'gaussian', 'zclip'):
        study, manifest = research_target(load_study(inputs, receipt, 'zscore' if kind == 'zclip' else 'rankx'), receipt, 'vwap5d')
        x = study.x
        if kind == 'gaussian':
            for d in daily_slices(study.dates):
                x[d] = gaussian(x[d])
        elif kind == 'zclip':
            np.clip(x, -3, 3, out=x)
        mask = study.masks['2020']
        first = int(np.searchsorted(study.dates, np.datetime64('2020-01-01')))
        y, dates = study.y[mask], study.dates[mask]
        assert study.known[mask].max() < np.datetime64('2020-01-01')
        _, counts = np.unique(dates, return_counts=True)
        weights = np.repeat(len(y) / (len(counts) * counts), counts)
        train_x = x[mask]
        for name, spec in cfg['variants'].items():
            if spec['x'] != kind:
                continue
            fit_y = target_values(y, dates, spec['y'])
            if spec['model'] == 'ridge':
                model = Ridge(alpha=.01 * weights.sum())
            else:
                params = dict(cfg['xgb'])
                params['objective'] = 'reg:pseudohubererror' if spec['model'] == 'huber' else 'reg:squarederror'
                if spec['model'] == 'huber':
                    params.update(huber_slope=.05, base_score=0.0)
                model = XGBRegressor(**params, n_jobs=threads)
            model.fit(train_x, fit_y, sample_weight=weights)
            predictions[name] = model.predict(x[first:])
            print(name, 'fitted', flush=True)
        if kind == 'rankx':
            # An auxiliary downside head estimates E[min(y,0)^2 | X].
            downside = np.minimum(y, 0)**2
            model = Ridge(alpha=.01 * weights.sum()).fit(train_x, downside, sample_weight=weights)
            risk = np.maximum(model.predict(x[first:]), 0)
            for penalty in (2, 5):
                predictions[f'aux_downside{penalty}'] = predictions['ridge_rank_raw'] - penalty * risk
            training = {'rows': int(mask.sum()), 'last_signal': str(dates[-1]), 'last_known': str(study.known[mask].max())}
    archived = ROOT / 'data/processed/a_share_liquidity_scores_v5'
    old = load_json(archived / 'manifest.json')
    score = archived / old['scores']['path']
    assert not old['holdout_accessed'] and sha256_file(score) == old['scores']['sha256']
    anchor = pd.read_parquet(score)
    keys = study.keys.slice(first)
    assert anchor[['security_id','trade_date','available_date']].equals(keys.select(['security_id','trade_date','available_date']).to_pandas())
    reference = anchor.boost_smooth_score.to_numpy()
    # Small signal mixtures test incremental value using the same allocation.
    for name, pred in list(predictions.items()):
        predictions[f'mix_{name}'] = .75 * ranks(reference, study.dates[first:]) + .25 * ranks(pred, study.dates[first:])
    predictions['liquid_reference'] = reference
    result = score_output(output, Path('fitted'), predictions, study, first, manifest['folds']['2020']['test'], 30)
    strategies = {f'rankx_{name}_vwap5d': f'{name}_score' for name in predictions}
    m = {**old, **result, 'strategies': strategies, 'training_rows': training['rows'], 'training_audit': training,
         'factor_columns': manifest['factor_columns'], 'reference_scores_sha256': sha256_file(score),
         'input_scores': {'liquidity_reference': sha256_file(score)},
         'transform': 'controlled', 'model_config_sha256': sha256_file(CONFIG), 'prepared_manifest_sha256': sha256_file(inputs/'manifest.json'),
         'variants': cfg['variants'], 'runner_sha256': sha256_file(Path(__file__))}
    (output / 'manifest.json').write_text(json.dumps(m, indent=2) + '\n')


def execute(cfg, phase, workers):
    root, source = ROOT / cfg['output'], ROOT / cfg['scores']
    dest = root / phase
    if (dest / 'manifest.json').exists():
        return
    names = list(load_json(source/'manifest.json')['strategies'])
    if phase in {'allocations', 'selection_controls'}:
        names = ['rankx_liquid_reference_vwap5d']
    if phase == 'verification':
        names = [cfg['verification_source']]
    market = root / 'market'
    stage([source], market, cfg['execution'], workers, list(load_json(source/'manifest.json')['strategies']))
    policies = {}
    for name in names:
        variants = cfg.get(phase, {'base': {}})
        for label, overrides in variants.items():
            policies[f'{name}__{label}'] = {'source': name, **cfg['base'], **overrides}
    spec = root / f'{phase}.yaml'
    spec.write_text(yaml.safe_dump(policies, sort_keys=False))
    replay(market, dest, workers, ROOT / cfg['execution']['listing_notices'], slippage='vwap_with_impact',
           st_exit_discount_bps=50, portfolio_config=spec)


def summarize(cfg):
    root = ROOT / cfg['output']
    runs = [root/'models', root/'allocations', root/'verification', root/'selection_controls']
    score_root = ROOT / cfg['scores']
    score_receipt = load_json(score_root/'manifest.json')
    ic_path = score_root / score_receipt['daily_ic']['path']
    assert sha256_file(ic_path) == score_receipt['daily_ic']['sha256']
    ic = pd.read_parquet(ic_path).mean(numeric_only=True)
    ic_by_source = {source: float(ic[column.removesuffix('_score')])
                    for source, column in score_receipt['strategies'].items()}
    benchmarks(ROOT/cfg['execution']['benchmarks'], runs, root/'excess.csv')
    rows, returns = [], {}
    liquidity = daily_liquidity()
    for run in runs:
        frame = pd.read_csv(run/'summary.csv').assign(phase=run.name)
        policies = load_json(run/'manifest.json')['portfolios']
        frame['rank_ic'] = frame.strategy.map(lambda name: ic_by_source[policies[name]['source']])
        concentration = {}
        for name in frame.strategy:
            n = pd.read_parquet(run/name/'nav.parquet')
            dates = pd.to_datetime(n.trade_date)
            returns[name] = pd.Series(n['return'].to_numpy(), index=dates)
            positions = pd.read_parquet(run/name/'positions.parquet', columns=['trade_date', 'market_value'])
            by_day = positions.groupby('trade_date').market_value
            total = by_day.sum()
            squared = positions.assign(square=positions.market_value**2).groupby('trade_date').square.sum()
            maximum = by_day.max() / n.set_index('trade_date').nav
            fills = pd.read_parquet(run/name/'fills.parquet', columns=['order_id', 'security_id', 'side', 'notional'])
            orders = pd.read_parquet(run/name/'orders.parquet', columns=['order_id', 'signal_date'])
            buys = fills[fills.side.eq('buy')].merge(orders, on='order_id', validate='one_to_one')
            keys = pd.MultiIndex.from_arrays([buys.signal_date, buys.security_id], names=liquidity.index.names)
            amounts = liquidity.reindex(keys).amount_mean_20d.to_numpy()
            concentration[name] = {'mean_effective_holdings': (total**2 / squared).mean(),
                                   'p95_max_stock_weight': maximum.quantile(.95),
                                   'buy_weighted_median_adv20': weighted_median(amounts, buys.notional.to_numpy())}
        rows.append(frame.join(pd.DataFrame(concentration).T, on='strategy'))
    daily = pd.DataFrame(returns)
    ref = 'rankx_liquid_reference_vwap5d__base'
    uncertainty = active_uncertainty(daily, daily[ref])
    table = pd.concat(rows, ignore_index=True).join(uncertainty, on='strategy')
    periods = {}
    for name, r in daily.items():
        periods[name] = {f'sharpe_{label}': np.sqrt(252)*v.mean()/v.std() for label,v in
                         [('2020_22',r[r.index.year<2023]),('2023_24',r[r.index.year>=2023])]}
    table = table.join(pd.DataFrame(periods).T, on='strategy')
    table.sort_values('sharpe',ascending=False).to_csv(root/'comparison.csv',index=False)
    m = {'protocol':cfg['protocol'],'holdout_accessed':False,'replays':len(table),'config_sha256':sha256_file(CONFIG),
         'files':{name:sha256_file(root/name) for name in ['comparison.csv','excess.csv']},
         'manifests':{p.name:sha256_file(p/'manifest.json') for p in runs}}
    (root/'matrix.json').write_text(json.dumps(m,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['fit','models','allocations','verification','selection_controls','summary'], required=True)
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--workers',type=int,default=16)
    a = p.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    with threadpool_limits(limits=a.threads):
        if a.phase == 'fit': fit(cfg,a.threads)
        elif a.phase == 'summary': summarize(cfg)
        else: execute(cfg,a.phase,a.workers)
