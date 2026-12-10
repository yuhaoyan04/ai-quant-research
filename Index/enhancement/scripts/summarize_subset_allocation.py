"""Paired subset-vs-diffuse effects and cumulative same-version candidate accounting."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from index_build.retrospective import paired_metrics
from index_build.sources import digest
from index_paths import ENHANCEMENT

NAME = 'csi1000-subset-comparisons-20261210-v1'
WINDOWS = [('development', '2020-01-01', '2024-12-31'),
           ('post_warmup_2021_2024', '2021-01-01', '2024-12-31')]


def source_manifests(study, prior):
    return {'study': digest(study/'manifest.json'), 'prior': digest(prior/'manifest.json'),
            'original_six': digest(prior.parent/'csi1000-alpha-allocation-20261210-v3/manifest.json')}


def tables(study, prior):
    daily = pd.read_csv(study/'daily.csv')
    direct = pd.read_csv(prior/'daily.csv')
    original_six = pd.read_csv(prior.parent/'csi1000-alpha-allocation-20261210-v3/daily.csv')
    old = pd.concat([original_six, direct.loc[direct.strategy.eq('newrank_guarded')]], ignore_index=True)
    if max(daily.trade_date.max(), old.trade_date.max()) > '2024-12-31':
        raise ValueError('Reserved strategy boundary crossed')
    for left, right in [('passive_weekly', 'passive_weekly'), ('causal_diffuse', 'newrank_guarded')]:
        a = daily.loc[daily.strategy.eq(left)].drop(columns='strategy').sort_values('trade_date').reset_index(drop=True)
        b = direct.loc[direct.strategy.eq(right)].drop(columns='strategy').sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    # The causal diffuse control is the already counted seventh candidate.
    combined = pd.concat([old, daily.loc[~daily.strategy.isin(['passive_weekly', 'causal_diffuse'])]], ignore_index=True)
    if combined.duplicated(['trade_date', 'strategy']).any() or combined.strategy.nunique() != 13:
        raise ValueError('Expected twelve unique active candidates and one passive')
    effects, families = [], []
    for label, start, end in WINDOWS:
        parts = []
        for signal in ['momentum', 'trend', 'causal']:
            control, candidate = signal+'_diffuse', signal+'_subset'
            result = paired_metrics(daily.loc[daily.strategy.isin([control, candidate])], control,
                                    start=start, end=end, label=label)
            row = result.loc[result.strategy.eq(candidate)].copy()
            row['signal'] = signal
            part = daily.loc[daily.trade_date.between(start, end)]
            net = part.pivot(index='trade_date', columns='strategy', values='net_return')
            fee = part.pivot(index='trade_date', columns='strategy', values='cost_fraction')
            row['annual_arithmetic_increment'] = 252*(net[candidate]-net[control]).mean()
            row['annual_fee_increment'] = 252*(fee[candidate]-fee[control]).mean()
            row['annual_gross_pnl_increment'] = row.annual_arithmetic_increment+row.annual_fee_increment
            parts.append(row)
        result = pd.concat(parts, ignore_index=True)
        ix = result.p_two_sided.sort_values().index
        p = result.loc[ix, 'p_two_sided'].to_numpy()
        result.loc[ix, 'holm_p_within_this_experiment'] = np.minimum(1, np.maximum.accumulate(p*(3-np.arange(3))))
        effects.append(result.rename(columns={'holm_p_within_this_experiment': 'holm_p_three_subset_effects'}))
        families.append(paired_metrics(combined, 'passive_weekly', start=start, end=end, label=label)
                        .rename(columns={'holm_p_within_this_experiment': 'holm_p_twelve_active'}))
    return daily, pd.concat(effects, ignore_index=True), pd.concat(families, ignore_index=True)


def render(daily, effects, path):
    wide = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    nav = (1+wide).cumprod()
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={'height_ratios': [2, 1]}, constrained_layout=True)
    for signal, color in zip(['momentum', 'trend', 'causal'], ['#2878b5', '#e87b24', '#488f42']):
        for mode, style in [('diffuse', '-'), ('subset', '--')]:
            axes[0].plot(pd.to_datetime(nav.index), nav[signal+'_'+mode]/nav.passive_weekly,
                         color=color, ls=style, label=signal+' / '+mode, lw=1.4)
    axes[0].axhline(1, color='#888888', lw=.7)
    axes[0].set(title='Net wealth relative to matched passive / 2020-2024 development', ylabel='Wealth ratio')
    axes[0].legend(ncol=3, fontsize=9)
    rows = effects.loc[effects.window.eq('development')].set_index('signal').loc[['momentum', 'trend', 'causal']]
    for i, row in enumerate(rows.itertuples()):
        axes[1].plot([row.net_excess_ci_low*100, row.net_excess_ci_high*100], [i, i], color='#536580', lw=2)
        axes[1].scatter(row.geometric_net_excess*100, i, color='#172d4d', zorder=3)
    axes[1].set_yticks(range(3), rows.index)
    axes[1].axvline(0, color='#999999', lw=.8)
    axes[1].set(xlabel='Subset over same-score diffuse: annual geometric increment (%)',
                title='Paired 20-session block bootstrap 95% intervals / 2,000 draws')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def valuation_bounds(daily):
    rows = []
    for strategy, g in daily.loc[~daily.strategy.eq('passive_weekly')].groupby('strategy'):
        g = g.sort_values('trade_date').copy()
        g['missing_cny'] = g.missing_held_return_weight*(g.prior_stock_cny+g.prior_cash_cny)
        g['missing_zero_loss_weight'] = g.missing_cny/g.nav
        last = g.iloc[-1]
        rows.append(dict(strategy=strategy, peak_outside_weight=g.outside_weight.max(),
                         terminal_outside_weight=last.outside_weight,
                         terminal_outside_cny=last.outside_weight*last.nav,
                         peak_missing_zero_loss_weight=g.missing_zero_loss_weight.max(),
                         terminal_missing_zero_loss_weight=last.missing_zero_loss_weight,
                         terminal_missing_zero_loss_cny=last.missing_cny))
    return pd.DataFrame(rows)


def mask_summary(study):
    decisions = pd.read_csv(study/'decisions.csv')
    rows = []
    for strategy, g in decisions.loc[decisions.mask_applied].groupby('strategy'):
        rows.append(dict(strategy=strategy, applied_decisions=len(g),
                         strict_decisions=int(g.mask_policy.eq('strict').sum()),
                         carry_decisions=int(g.mask_policy.eq('carry').sum()),
                         retained_decisions=int(g.status.str.endswith('_retain_actual').sum()),
                         max_target_overweight_increase=g.nonselected_existing_overweight_increase_max.max(),
                         max_inherited_buy_cny=g.inherited_nonselected_buy_cny.max(),
                         max_target_nonselected_positive_weight=g.target_nonselected_positive_weight.max(),
                         max_postfill_nonselected_positive_weight=g.postfill_nonselected_positive_weight.max(),
                         max_inherited_nonselected_active_weight=g.inherited_nonselected_active_weight.max(),
                         max_postopen_nonselected_increase=g.postopen_nonselected_overweight_increase.max()))
    return pd.DataFrame(rows)


def summarize(study, prior, output):
    output.mkdir(parents=True, exist_ok=False)
    daily, effects, family = tables(study, prior)
    effects.to_csv(output/'paired_subset_effects.csv', index=False)
    family.to_csv(output/'combined_holm12_metrics.csv', index=False)
    valuation_bounds(daily).to_csv(output/'valuation_bounds.csv', index=False)
    mask_summary(study).to_csv(output/'mask_execution_summary.csv', index=False)
    render(daily, effects, output/'subset_comparison.png')
    manifest = dict(scope='Previously viewed development only; no strategy promotion',
                    holdout_accessed=False, bootstrap_sessions=20, bootstrap_draws=2000,
                    subset_effect_family_size=3, cumulative_same_version_family_size=12,
                    prior_research_selection_not_erased=True,
                    mask_summary_scope='Only the 242 applied decisions per subset; the 15 disabled warmup decisions are excluded from mask-bound maxima.',
                    pnl_decomposition='Annual arithmetic net difference = observed-path gross P&L difference minus fee difference. Gross P&L adds back realized fees on each own path; it is not a fee-free target/account rerun. Added as descriptive diagnosis after observing the six cells.',
                    valuation='Zero-mark bounds on positions lacking return comparisons; not a valuation or loss forecast. Outside includes quoted stocks. Bounds overlap and must not be added.',
                    duplicate_control='causal_diffuse exactly equals frozen newrank_guarded; counted once',
                    sources=source_manifests(study, prior),
                    source_code_sha256=digest(Path(__file__)),
                    files_sha256={p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def check(study, prior, output):
    meta = json.loads((output/'manifest.json').read_text())
    if meta['holdout_accessed'] or meta['source_code_sha256'] != digest(Path(__file__)):
        raise ValueError('Invalid subset comparison boundary or source')
    if meta['sources'] != source_manifests(study, prior):
        raise ValueError('Comparison inputs changed')
    for name, value in meta['files_sha256'].items():
        if digest(output/name) != value:
            raise ValueError('Changed comparison file: '+name)
    daily, effects, family = tables(study, prior)
    for expected, name in [(effects, 'paired_subset_effects.csv'), (family, 'combined_holm12_metrics.csv'),
                           (valuation_bounds(daily), 'valuation_bounds.csv'), (mask_summary(study), 'mask_execution_summary.csv')]:
        actual = pd.read_csv(output/name)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-12)
    print('Subset paired effects, twelve unique candidates and exact controls verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ENHANCEMENT/'analysis/csi1000-weekly-subsets-20261210-v1')
    parser.add_argument('--prior', type=Path, default=ENHANCEMENT/'analysis/csi1000-newrank-guarded-20261210-v2')
    parser.add_argument('--output', type=Path, default=ENHANCEMENT/'analysis'/NAME)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    (check if args.check else summarize)(args.study, args.prior, args.output)
