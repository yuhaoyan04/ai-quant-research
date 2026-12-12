"""Chinese presentation of the existing main-strategy ledger; no strategy replay."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates as mdates
import numpy as np
import pandas as pd

from render_reader_data_cost_figures import plot_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis/csi1000-reader-strategy-figures-20261212-v1'
DEV = ROOT/'analysis/csi1000-consensus-portfolios-20261211-v1/daily.csv'
HISTORY = ROOT/'analysis/csi1000-final-reserved-20261211-v1/daily.csv'
ARMS = ['hgb_mean_fast20', 'passive_weekly']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    if OUT.exists():
        raise FileExistsError('Choose a new presentation version')
    OUT.mkdir(parents=True)
    parts = [pd.read_csv(p, float_precision='round_trip') for p in [DEV, HISTORY]]
    d = pd.concat([x.loc[x.strategy.isin(ARMS)] for x in parts], ignore_index=True)
    assert len(d) == 3342 and not d.duplicated(['trade_date', 'strategy']).any()
    assert (d.trade_date.min(), d.trade_date.max()) == ('2020-01-02', '2026-11-25')
    for arm in ARMS:
        a = d.loc[d.strategy.eq(arm)].sort_values('trade_date')
        np.testing.assert_allclose(a.nav.to_numpy(), 1e9*np.cumprod(1+a.net_return.to_numpy()), rtol=2e-13)
        old_end = parts[0].loc[parts[0].strategy.eq(arm)].iloc[-1].nav
        new_start = parts[1].loc[parts[1].strategy.eq(arm)].iloc[0]
        np.testing.assert_allclose(old_end, new_start.prior_stock_cny+new_start.prior_cash_cny, rtol=1e-14)
    nav = d.pivot(index='trade_date', columns='strategy', values='nav').sort_index()/1e7
    nav.loc['2019-12-31'] = 100.; nav = nav.sort_index()
    nav['relative_percent'] = (nav[ARMS[0]]/nav[ARMS[1]]-1)*100
    nav.to_csv(OUT/'main_strategy_nav.csv')
    plot_style()
    dates = pd.to_datetime(nav.index)
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 7.7), sharex=True,
                             gridspec_kw={'height_ratios': [1.6, 1]}, layout='constrained')
    fig.suptitle('周频增强：总净值与相对收益分开观察', fontsize=17, weight='bold')
    axes[0].plot(dates, nav[ARMS[1]], color='#202b33', linewidth=2.8, label='同执行被动账户')
    axes[0].plot(dates, nav[ARMS[0]], color='#137d86', linewidth=1.8, label='周频增强账户')
    axes[0].set_ylabel('扣费账户净值（初始＝100）')
    axes[0].legend(loc='upper left', ncols=2)
    axes[1].plot(dates, nav.relative_percent, color='#137d86', linewidth=2.1)
    axes[1].axhline(0, color='#929da3', linewidth=.8)
    axes[1].set_ylabel('增强／被动净值比 − 1（%）')
    for ax in axes:
        ax.axvspan(pd.Timestamp('2025-01-01'), dates[-1], color='#e6edf6', alpha=.75, zorder=0)
        ax.axvline(pd.Timestamp('2025-01-01'), color='#586b88', linestyle='--', linewidth=1)
        ax.grid(axis='y', alpha=.2)
    axes[0].text(.04, .12, '开发区间：2020—2024', transform=axes[0].transAxes, color='#62717d')
    axes[0].text(.77, .12, '历史检验区间', transform=axes[0].transAxes, color='#405775')
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[1].set_xlabel('交易日期；2026年数据截至11月25日')
    fig.savefig(OUT/'main_strategy_nav.png', dpi=170)
    plt.close(fig)
    caption = ('两账户均从2020年10亿元开始，2025年延续原持仓与现金，不重置资金。'
               '上图为扣费总净值，下图为增强/同执行被动净值比减1；阴影为2025—2026年11月25日历史检验区间。'
               '曲线只重绘已有账本，不重新选择策略或计算新候选收益。')
    (OUT/'caption.txt').write_text(caption+'\n')
    (OUT/'manifest.json').write_text(json.dumps(dict(presentation_only=True, strategy_replayed=False,
        source_sha256=sha(Path(__file__)), source_files={str(p.relative_to(ROOT.parent)):sha(p) for p in [DEV,HISTORY]},
        files_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}), indent=2)+'\n')


def check():
    m = json.loads((OUT/'manifest.json').read_text())
    assert not m['strategy_replayed'] and m['source_sha256'] == sha(Path(__file__))
    for n, pin in m['files_sha256'].items(): assert sha(OUT/n) == pin, n
    for n, pin in m['source_files'].items(): assert sha(ROOT.parent/n) == pin, n
    print('PASS existing main-strategy ledger, continuity and Chinese figure hashes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    (check if p.parse_args().check else build)()
