"""Render aggregate retrospective results; captions and units remain in the report."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


COLORS = {'lagged_tails': '#40627b', 'model_blend': '#a18043',
          'smooth_two_weeks': '#718fbc', 'cost_projected_tails': '#07856c'}
LABELS = {'lagged_tails': 'Lagged tails', 'model_blend': 'Model blend',
          'smooth_two_weeks': 'Two-week signal mean', 'cost_projected_tails': 'Cost projection'}


def clean(ax):
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replication', type=Path, required=True)
    parser.add_argument('--enhancement', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.replication / 'daily.csv')
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(11, 6.5),
                                      gridspec_kw={'height_ratios': [2, 1]}, layout='constrained')
    sample = d.drop_duplicates('trade_date')
    top.plot(pd.to_datetime(sample.trade_date), sample.official_total_nav, color='#222c3b', label='Official total return', lw=1.6)
    for name, color, label in [('previous_verified_events', '#b58a58', 'Before event repair'),
                               ('corrected_official_events', '#07856c', 'Corrected official events')]:
        panel = d.loc[d.variant.eq(name)]
        x = pd.to_datetime(panel.trade_date)
        top.plot(x, panel.total_nav, color=color, label=label, lw=1., alpha=.85)
        bottom.plot(x, panel.total_nav/panel.official_total_nav-1, color=color, label=label, lw=1.1)
    top.set_title('CSI 1000: same 2,933 daily returns, corrected 2022 review', loc='left', weight='bold')
    top.set_ylabel('Total-return NAV (initial 100)')
    top.legend(frameon=False, fontsize=9)
    bottom.set_ylabel('Relative cumulative gap')
    bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    bottom.axhline(0, color='#334155', lw=.6)
    for ax in (top, bottom): clean(ax)
    fig.savefig(args.output / 'retrospective_replication.png', dpi=170)
    plt.close(fig)

    daily = pd.read_csv(args.enhancement / 'daily.csv')
    m = pd.read_csv(args.enhancement / 'metrics.csv')
    daily = daily.loc[daily.trade_date.between('2022-01-01', '2024-12-31')]
    wide = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    fig = plt.figure(figsize=(11, 8), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
    top, lower, right = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    base = np.cumprod(1+wide.passive_weekly)
    for name, color in COLORS.items():
        relative = np.cumprod(1+wide[name])/base-1
        top.plot(pd.to_datetime(wide.index), relative, label=LABELS[name], color=color,
                 lw=1.8 if name == 'cost_projected_tails' else 1.1)
    top.axvspan(pd.Timestamp('2024-01-01'), pd.to_datetime(wide.index[-1]), color='#e6c999', alpha=.16)
    top.set_title('Conditional weekly enhancement: CNY 1bn, lagged scores, modeled trading costs', loc='left', weight='bold', fontsize=12)
    top.set_ylabel('Cumulative net excess / matched passive')
    top.set_xlim(pd.to_datetime(wide.index[0]), pd.to_datetime(wide.index[-1]))
    top.yaxis.set_major_formatter(PercentFormatter(1))
    top.legend(frameon=False, fontsize=9, ncol=2)
    windows = [('diagnostic_2022_2023', '2022–2023'), ('diagnostic_2024', '2024')]
    for j, name in enumerate(COLORS):
        panel = m.set_index(['window', 'strategy'])
        position = np.arange(len(windows))+(j-1.5)*.19
        lower.bar(position, [panel.at[(w,name),'geometric_net_excess'] for w,_ in windows],
                  width=.18, color=COLORS[name], label=LABELS[name])
        right.bar(position, [panel.at[(w,name),'active_sharpe'] for w,_ in windows], width=.18, color=COLORS[name])
    for ax in [lower, right]:
        ax.set_xticks(range(len(windows)), [label for _,label in windows])
        ax.axhline(0, color='#334155', lw=.6)
    lower.set_ylabel('Geometric annualized net excess')
    lower.yaxis.set_major_formatter(PercentFormatter(1))
    right.set_ylabel('Active Sharpe vs matched passive')
    for ax in (top, lower, right): clean(ax)
    fig.savefig(args.output / 'retrospective_enhancement.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
