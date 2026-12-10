"""Paired development diagnostics for four prespecified supervised score variants."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.retrospective import paired_metrics
from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_oldsignal_refinement import read_inputs as previous_inputs, holm, WINDOWS

STUDY = 'csi1000-supervised-enhancement-20261210-v1'
NAME = 'csi1000-supervised-comparisons-20261210-v1'
CONTROL = 'raw_old_guarded'
CANDIDATES = ['ridge_rank', 'hgb_rank', 'ridge_old_blend', 'hgb_old_blend']
LABELS = ['Ridge', 'Histogram boosting', 'Ridge + old', 'Boosting + old']


def inputs(analysis):
    old, family = previous_inputs(analysis)
    study = pd.read_csv(analysis / STUDY / 'daily.csv')
    for arm in [CONTROL, 'passive_weekly']:
        p = study.loc[study.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        q = old.loc[old.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(p, q, check_exact=True)
    if set(study.strategy) != {CONTROL, 'passive_weekly', *CANDIDATES}:
        raise ValueError('All six prespecified accounts must be present')
    family = pd.concat([family, study.loc[study.strategy.isin(CANDIDATES)]], ignore_index=True)
    if family.duplicated(['trade_date', 'strategy']).any() or family.strategy.nunique() != 20:
        raise ValueError('Expected nineteen distinct active candidates plus the passive control')
    if study.trade_date.max() > '2024-12-31':
        raise ValueError('Reserved strategy boundary crossed')
    return study, family


def generate(analysis):
    study, family = inputs(analysis)
    pairs, families = [], []
    for label, start, end in WINDOWS:
        table = paired_metrics(study, CONTROL, start=start, end=end, label=label)
        table = table.loc[table.strategy.isin(CANDIDATES)].copy()
        table['holm_p_four_net_increments'] = holm(table.p_two_sided)
        table = table.drop(columns='holm_p_within_this_experiment')
        g = study.loc[study.trade_date.between(start, end)]
        wide = g.pivot(index='trade_date', columns='strategy', values='net_return')
        fees = g.pivot(index='trade_date', columns='strategy', values='cost_fraction')
        n = len(wide)
        starts = np.random.default_rng(852).integers(n, size=(2000, (n + 19) // 20))
        draw = (starts[:, :, None] + np.arange(20)).reshape(2000, -1)[:, :n] % n
        base = (wide[CONTROL] - wide.passive_weekly).to_numpy()
        base_ir = np.sqrt(252) * base.mean() / base.std(ddof=1)
        boot_base = np.sqrt(252) * base[draw].mean(axis=1) / base[draw].std(axis=1, ddof=1)
        for i, row in table.iterrows():
            e = (wide[row.strategy] - wide.passive_weekly).to_numpy()
            observed = np.sqrt(252) * e.mean() / e.std(ddof=1) - base_ir
            boot = np.sqrt(252) * e[draw].mean(axis=1) / e[draw].std(axis=1, ddof=1) - boot_base
            lo, hi = np.quantile(boot, [.025, .975])
            table.loc[i, 'active_ir_difference'] = observed
            table.loc[i, 'active_ir_difference_ci_low'] = lo
            table.loc[i, 'active_ir_difference_ci_high'] = hi
            table.loc[i, 'ir_difference_centered_bootstrap_p'] = (1 + (np.abs(boot - observed) >= abs(observed)).sum()) / 2001
            fee = 252 * (fees[row.strategy] - fees[CONTROL]).mean()
            net = 252 * (wide[row.strategy] - wide[CONTROL]).mean()
            table.loc[i, 'annual_arithmetic_net_increment'] = net
            table.loc[i, 'annual_fee_increment'] = fee
            table.loc[i, 'annual_observed_gross_increment'] = net + fee
        table['holm_p_four_ir_differences'] = holm(table.ir_difference_centered_bootstrap_p)
        pairs.append(table)
        all_metrics = paired_metrics(family, 'passive_weekly', start=start, end=end, label=label)
        families.append(all_metrics.rename(columns={'holm_p_within_this_experiment': 'holm_p_nineteen_active'}))
    bounds = []
    for name, g in study.loc[study.strategy.ne('passive_weekly')].groupby('strategy'):
        g = g.sort_values('trade_date')
        last = g.iloc[-1]
        bounds.append(dict(strategy=name, peak_outside_weight=g.outside_weight.max(),
                           terminal_outside_weight=last.outside_weight,
                           terminal_missing_zero_loss_weight=last.missing_held_return_weight,
                           terminal_missing_zero_loss_cny=last.missing_held_return_weight * (last.prior_stock_cny + last.prior_cash_cny)))
    return pd.concat(pairs, ignore_index=True), pd.concat(families, ignore_index=True), pd.DataFrame(bounds)


def pins(analysis):
    names = [STUDY, 'csi1000-oldsignal-refinement-20261210-v2',
             'csi1000-alpha-allocation-20261210-v3', 'csi1000-newrank-guarded-20261210-v2',
             'csi1000-weekly-subsets-20261210-v1']
    return {n: digest(analysis / n / 'manifest.json') for n in names}


def render(analysis, output, family):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    daily, _ = inputs(analysis)
    wide = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    wealth = (1 + wide).cumprod()
    dates = pd.to_datetime(wealth.index)
    names, labels = [CONTROL, *CANDIDATES], ['Old signal', *LABELS]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for name, label in zip(names, labels):
        axes[0].plot(dates, 100 * (wealth[name] / wealth.passive_weekly - 1), label=label, lw=1.3)
    axes[0].set(title='Fixed supervised models / 2020-2024 development / CNY 1bn', ylabel='Net wealth relative to passive (%)')
    axes[0].legend(ncol=3, fontsize=9)
    x = np.arange(5)
    for label, offset, title in [('development', -.18, '2020-2024'), ('common_2021_2024', .18, '2021-2024')]:
        metrics = family.loc[family.window.eq(label)].set_index('strategy')
        vals = [metrics.loc['oldalpha_guarded' if n == CONTROL else n, 'active_sharpe'] for n in names]
        axes[1].bar(x + offset, vals, width=.33, label=title)
    axes[1].set_xticks(x, ['Old', 'Ridge', 'Boosting', 'Ridge + old', 'Boosting + old'])
    axes[1].set(ylabel='Active Sharpe / information ratio', title='Both prespecified windows; final test remains sealed')
    axes[1].legend()
    for ax in axes:
        ax.axhline(0, color='#777777', lw=.7)
        ax.grid(axis='y', alpha=.2)
    fig.savefig(output / 'supervised_comparison.png', dpi=160)
    plt.close(fig)


def run(output, check=False):
    analysis = output.parent
    source = {'summarize_supervised_enhancement.py': digest(Path(__file__)),
              'summarize_oldsignal_refinement.py': digest(Path(__file__).with_name('summarize_oldsignal_refinement.py'))}
    if check:
        meta = json.loads((output / 'manifest.json').read_text())
        assert meta['source_pins'] == pins(analysis) and meta['source_code_sha256'] == source
        for n, h in meta['files_sha256'].items():
            assert digest(output / n) == h, n
    elif output.exists():
        raise FileExistsError('Use a fresh destination')
    pairs, family, bounds = generate(analysis)
    for name, frame in [('paired_increments.csv', pairs), ('combined_holm19_metrics.csv', family), ('valuation_bounds.csv', bounds)]:
        if check:
            pd.testing.assert_frame_equal(pd.read_csv(output / name), frame, check_dtype=False, atol=1e-12, rtol=1e-10)
        else:
            output.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output / name, index=False)
    if not check:
        render(analysis, output, family)
        meta = dict(scope='Conditional development-only supervised model comparison', candidates=CANDIDATES,
                    control=CONTROL, holdout_accessed=False, strategy_promoted=False,
                    source_pins=pins(analysis), source_code_sha256=source,
                    bootstrap=dict(block_sessions=20, draws=2000, seed=852,
                                   inference='Paired percentile interval and centered bootstrap diagnostic; not an exact finite-sample test'),
                    multiplicity='Four IR increments primary; four net increments secondary; nineteen unique same-version active versus passive. These families cannot erase prior research selection.',
                    gross_attribution='Observed-path arithmetic net P&L plus fees; not a frictionless counterfactual',
                    files_sha256={p.name: digest(p) for p in output.iterdir() if p.is_file()})
        (output / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('Four paired supervised increments and nineteen-active accounting verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ENHANCEMENT / 'analysis' / NAME)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    run(args.output, args.check)
