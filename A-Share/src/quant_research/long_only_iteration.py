"""Controlled portfolio ablations and a declared paired research gate."""
import numpy as np
import pandas as pd


def planned_specs(config):
    if config['research_end_exclusive'] != '2025-01-01' or config['holdout_accessed']:
        raise ValueError('Long-only iteration must stay inside the research interval')
    if config['new_fitting_enabled']:
        raise ValueError('This study isolates portfolio changes with fixed predictions')
    result = []
    for label in config['labels']:
        if label not in {'close5d', 'open5d'}:
            raise ValueError('Unknown execution clock')
        for cut in config['folds']:
            if not 2020 <= cut <= 2024:
                raise ValueError('Nonresearch fold')
            for variant, overrides in config['variants'].items():
                result.append(dict(config['fixed'], **dict(
                    id=f'long68__{label}__{cut}__{variant}',
                    variant=variant, label=label, cut=f'{cut}-01-01',
                    start=f'{cut}-01-01', kind='fold_safe_blend',
                    model=config['fixed']['signal'], x='rank', y='median',
                    borrow_rate=0.08, short_pool='liquid', **overrides)))
    return result


def paired_gate(frame, config):
    """No best-window selection: every label must pass all declared conditions."""
    expected = planned_specs(config)
    if set(frame.id) != {s['id'] for s in expected} or frame.id.duplicated().any():
        raise ValueError('Incomplete or duplicated experimental matrix')
    metrics = ['sharpe', 'cagr', 'max_drawdown', 'mean_long']
    if not np.isfinite(frame[metrics].to_numpy(float)).all():
        raise ValueError('Nonfinite account metrics')
    if not frame.audited.all():
        raise ValueError('An unaudited account cannot enter candidate selection')
    g = config['promotion_gate']
    rows = []
    for variant in config['variants']:
        if variant == 'control':
            continue
        for label in config['labels']:
            base = frame.loc[frame.variant.eq('control') & frame.label.eq(label)].set_index('cut').sort_index()
            candidate = frame.loc[frame.variant.eq(variant) & frame.label.eq(label)].set_index('cut').sort_index()
            if not candidate.index.equals(base.index) or len(base) != len(config['folds']):
                raise ValueError('Paired fold mismatch')
            delta = candidate.sharpe - base.sharpe
            checks = dict(
                enough_wins=int((delta > 0).sum()) >= g['min_paired_sharpe_wins_per_label'],
                median_gain=float(delta.median()) >= g['min_median_sharpe_gain'],
                drawdown=float(candidate.max_drawdown.median() - base.max_drawdown.median()) <= g['max_median_drawdown_increase'],
                worst_cagr=float(candidate.cagr.min() - base.cagr.min()) >= -g['max_worst_cagr_decrease'],
                invested=float(candidate.mean_long.min()) >= g['min_mean_long_exposure'],
            )
            rows.append(dict(variant=variant, label=label,
                             sharpe_wins=int((delta > 0).sum()),
                             paired_sharpe_gain_median=float(delta.median()),
                             passed=all(checks.values()), checks=checks))
    return rows
