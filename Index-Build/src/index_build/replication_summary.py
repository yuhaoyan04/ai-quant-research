"""Compare price and total-return NAVs and audit tracking-error stability."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, MonthLocator, YearLocator
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from index_build.broad_replay import NAMES, REFERENCE_CAPITAL, STRATEGIES
from index_build.csi1000_history import EXPERIMENTS


TICKERS = {**NAMES, '000852': 'CSI 1000'}
ORDER = ['000852', '000300', '000905', '000906', '930050']
ROLLING = (63, 126)
LIMIT = .005
CSI1000_RECENT_ANCHOR = pd.Timestamp('2023-12-08')


def nav_series(rows, baseline, final):
    prices = rows.loc[rows['variant'].eq(baseline)].set_index('trade_date', verify_integrity=True).sort_index()
    replica = rows.loc[rows['variant'].eq(final)].set_index('trade_date', verify_integrity=True).sort_index()
    if not prices.index.equals(replica.index) or len(replica) <= max(ROLLING):
        raise ValueError('Expected matching baseline and final replay sessions')
    columns = ['official_price_return', 'official_total_return', 'price_return', 'total_return']
    for frame in (prices, replica):
        returns = frame[columns]
        if (not returns.iloc[0].isna().all() or not np.isfinite(returns.iloc[1:]).all().all()
                or not returns.iloc[1:].gt(-1).all().all()):
            raise ValueError('Invalid or incomplete daily returns')
    if not prices[columns[:2]].equals(replica[columns[:2]]):
        raise ValueError('The benchmark differs between the baseline and final replay')

    result = replica[columns].rename(columns={'price_return': 'replica_price_return', 'total_return': 'replica_total_return'}).copy()
    result['dividend_factor'] = (1 + prices['total_return']) / (1 + prices['price_return'])
    result['adjusted_official_return'] = (1 + result['official_price_return']) * result['dividend_factor'] - 1
    for series in ('official_price', 'official_total', 'replica_price', 'replica_total', 'adjusted_official'):
        result[f'{series}_nav'] = (1 + result[f'{series}_return'].fillna(0)).cumprod() * 100
    for basis in ('price', 'total'):
        result[f'{basis}_active'] = result[f'replica_{basis}_return'] - result[f'official_{basis}_return']
        for length in ROLLING:
            result[f'{basis}_te_{length}'] = result[f'{basis}_active'].rolling(length).std() * np.sqrt(252)
    return result.reset_index()


def evaluate(data, common_anchor):
    acceptance, yearly = [], []
    for code, group in data.groupby('index_code', sort=False):
        scopes = {'full': group, 'common': group.loc[group['trade_date'].ge(common_anchor)]}
        if code == '000852':
            scopes['recent'] = group.loc[group['trade_date'].ge(CSI1000_RECENT_ANCHOR)]
        for scope, block in scopes.items():
            end, anchor = block['trade_date'].iat[-1], block['trade_date'].iat[0]
            body = block.iloc[1:].set_index('trade_date')
            for basis in ('price', 'total'):
                active = body[f'{basis}_active']
                full = active.std() * np.sqrt(252)
                for length in ROLLING:
                    tracking = active.rolling(length).std().dropna() * np.sqrt(252)
                    acceptance.append({'index_code': code, 'scope': scope, 'basis': basis, 'anchor': anchor,
                                       'through': end, 'days': len(active), 'full_tracking_error': full,
                                       'rolling_sessions': length, 'windows': len(tracking),
                                       'maximum_rolling_tracking_error': tracking.max(), 'peak_window_end': tracking.idxmax(),
                                       'windows_above_limit': tracking.gt(LIMIT).sum(), 'limit': LIMIT,
                                       'pass': full <= LIMIT and tracking.max() <= LIMIT})
        for year, block in group.iloc[1:].groupby(group.iloc[1:]['trade_date'].dt.year):
            for basis in ('price', 'total'):
                yearly.append({'index_code': code, 'year': year, 'basis': basis, 'days': len(block),
                               'tracking_error': block[f'{basis}_active'].std() * np.sqrt(252)})
    return pd.DataFrame(acceptance), pd.DataFrame(yearly)


def draw(data, output):
    fig = Figure(figsize=(13, 9), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2).flatten()
    series = [
        ('official_price_nav', 'Official price', '#4c5560', '--', 1.25),
        ('adjusted_official_nav', 'Official price + estimated dividend adjustment', '#bf691a', '-', 1.55),
        ('replica_total_nav', 'Final replica total return', '#005a86', ':', 1.65),
    ]
    for code, axis in zip(ORDER, axes):
        rows = data.loc[data['index_code'].eq(code)]
        for name, label, color, style, width in series:
            axis.plot(rows['trade_date'], rows[name], label=label, color=color, linestyle=style, linewidth=width)
        span = (rows['trade_date'].iat[-1] - rows['trade_date'].iat[0]).days
        long_history = span > 6 * 366
        locator = YearLocator(2) if long_history else MonthLocator(interval=6 if span > 366 else 2)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(DateFormatter('%Y' if long_history else '%Y-%m'))
        axis.set_title(f'{TICKERS[code]} ({code})', loc='left', fontweight='bold')
        axis.set_ylabel('NAV (base 100)')
        axis.grid(axis='y', color='#d9dfe3', linewidth=.65)
        axis.spines[['top', 'right']].set_visible(False)
    axes[-1].axis('off')
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc='center left', frameon=False, fontsize=10, labelspacing=1.3, handlelength=3)
    fig.savefig(output / 'nav_comparison.png', dpi=155)

    fig = Figure(figsize=(11, 3.6), layout='constrained')
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    rows = data.loc[data['index_code'].eq('000852')]
    for length, color in [(63, '#005a86'), (126, '#bf691a')]:
        values = rows[[f'price_te_{length}', f'total_te_{length}']].max(axis=1)
        axis.plot(rows['trade_date'], values, color=color, linewidth=1.2, label=f'{length} sessions')
    axis.axhline(LIMIT, color='#46505a', linestyle='--', linewidth=1, label='0.50% limit')
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    axis.set_title('CSI 1000 | Higher of price and total-return tracking error', loc='left')
    axis.set_ylabel('Annualized tracking error')
    axis.legend(frameon=False, ncols=3)
    axis.grid(axis='y', color='#d9dfe3', linewidth=.65)
    axis.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / 'csi1000_rolling_error.png', dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broad', type=Path, default=Path('reports/broad_replay_final/daily.csv'))
    parser.add_argument('--csi1000', type=Path, default=Path('reports/csi1000_history_verified/daily.csv'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')
    broad = pd.read_csv(args.broad, dtype={'index_code': str}, parse_dates=['trade_date'])
    csi1000 = pd.read_csv(args.csi1000, parse_dates=['trade_date'])
    records = [nav_series(csi1000, *EXPERIMENTS).assign(index_code='000852')]
    for code, rows in broad.groupby('index_code'):
        final = REFERENCE_CAPITAL if code == '930050' else STRATEGIES[1]
        records.append(nav_series(rows, STRATEGIES[0], final).assign(index_code=code))
    data = pd.concat(records, ignore_index=True)
    if set(data['index_code']) != set(ORDER):
        raise ValueError('Expected five index replicas')
    calendar = pd.Index(records[0]['trade_date'])
    for frame in records[1:]:
        actual = pd.Index(frame['trade_date'])
        if not actual.equals(calendar[calendar >= actual[0]]):
            raise ValueError('Inconsistent replay calendars')
    common = data.groupby('index_code')['trade_date'].min().max()
    acceptance, yearly = evaluate(data, common)
    args.output.mkdir(parents=True)
    data.to_csv(args.output / 'daily_nav.csv', index=False)
    acceptance.to_csv(args.output / 'stability.csv', index=False)
    yearly.to_csv(args.output / 'yearly_tracking_error.csv', index=False)
    draw(data, args.output)


if __name__ == '__main__':
    main()
