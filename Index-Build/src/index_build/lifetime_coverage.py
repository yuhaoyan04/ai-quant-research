"""Build publication-to-latest index charts and a daily replay coverage audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, MonthLocator, YearLocator
from matplotlib.figure import Figure


INDICES = {
    '000300': ('CSI 300', '2005-04-08', 'H00300'),
    '000905': ('CSI 500', '2007-01-15', 'H00905'),
    '000906': ('CSI 800', '2007-01-15', 'H00906'),
    '000852': ('CSI 1000', '2014-10-17', 'H00852'),
    '930050': ('CSI A50', '2024-01-02', '930050CNY010'),
}
REPLAY_FIELDS = ['replica_total_return', 'replica_price_return', 'dividend_factor']


def official_closes(source, cache, code, total_code):
    columns = ['official_price_close', 'official_total_close']
    old = source.loc[source['index_code'].eq(code), columns]
    closes = []
    for ticker, column in zip((code, total_code), columns, strict=True):
        parts = [old[column]]
        files = list(cache.glob(f'benchmark-{ticker}.json')) + sorted(cache.glob(f'benchmark-{ticker}-*.json'))
        for file in files:
            payload = pd.DataFrame(json.loads(file.read_bytes())['data'])
            if not payload.empty:
                if not payload['indexCode'].eq(ticker).all():
                    raise ValueError(f'Unexpected index in {file}')
                dates = pd.to_datetime(payload['tradeDate'], format='%Y%m%d')
                series = pd.Series(payload['close'].to_numpy(dtype=float), index=dates, name=column)
                parts.append(series)
        observations = pd.concat(parts)
        if observations.empty or observations.groupby(level=0).nunique().gt(1).any():
            raise ValueError(f'Missing or conflicting closing levels for {ticker}')
        closes.append(observations.groupby(level=0).first().sort_index())
    price, total = closes
    # Some publisher responses also carry weekend opening records at query boundaries.
    return pd.concat([price, total], axis=1)


def segmented_nav(rows, returns, official, source):
    """Compound only adjacent returns from the same replay and retain each anchor."""
    observed = rows[returns].notna()
    segment_start = observed & (~observed.shift(fill_value=False) | source.ne(source.shift()))
    keys = segment_start.cumsum().where(observed)
    result = pd.DataFrame({'anchor': pd.NaT, 'segment': np.nan, 'plot': np.nan}, index=rows.index)
    for _, values in rows.loc[observed, returns].groupby(keys):
        first_position = rows.index.get_loc(values.index[0])
        anchor = rows.index[first_position - 1]
        nav = (1 + values).cumprod()
        result.loc[values.index, 'anchor'] = anchor
        result.loc[values.index, 'segment'] = nav * 100
        result.loc[values.index, 'plot'] = nav * rows.at[anchor, official]
    return result


def daily_history(code, closes, calendar, standard, earlier):
    _, launch, _ = INDICES[code]
    price = closes['official_price_close'].dropna().sort_index()
    if price.empty:
        raise ValueError(f'Missing official prices for {code}')
    dates = calendar[(calendar >= launch) & (calendar <= price.index.max())]
    # Only append business dates beyond the archived calendar with a publisher price.
    dates = dates.union(price.index[(price.index > calendar.max()) & (price.index.dayofweek < 5)])
    rows = closes.reindex(dates).rename_axis('trade_date')
    if rows.empty or rows.index[0] != pd.Timestamp(launch):
        raise ValueError(f'Missing launch session for {code}')
    if not np.isfinite(rows).all().all() or not rows.gt(0).all().all():
        invalid = rows.index[~(np.isfinite(rows) & rows.gt(0)).all(axis=1)]
        raise ValueError(f'Invalid or missing official closes for {code}: {list(invalid)}')
    for basis in ('price', 'total'):
        close = rows[f'official_{basis}_close']
        rows[f'official_{basis}_return'] = close.div(close.shift()) - 1
        rows[f'official_{basis}_nav'] = close / close.iat[0] * 100

    if not standard.index.isin(rows.index).all() or not earlier.index.isin(rows.index).all():
        raise ValueError(f'Found replay dates outside the official series for {code}')
    selected = standard[REPLAY_FIELDS].reindex(rows.index)
    rows[REPLAY_FIELDS] = selected
    rows['replay_source'] = pd.Series(pd.NA, index=rows.index, dtype='string')
    rows.loc[selected['replica_total_return'].notna(), 'replay_source'] = 'index_build'
    rows['replay_status'] = 'historical_inputs_missing'
    rows.loc[rows.index > calendar.max(), 'replay_status'] = 'after_local_stock_cutoff'
    rows.loc[selected['replica_total_return'].notna(), 'replay_status'] = 'replicated'
    if not earlier.empty:
        historical = earlier.reindex(rows.index)
        use_earlier = selected['replica_total_return'].isna() & historical['replicated_return'].notna()
        rows.loc[use_earlier, 'replica_total_return'] = historical.loc[use_earlier, 'replicated_return']
        rows.loc[use_earlier, 'replay_source'] = historical.loc[use_earlier, 'source']
        available_status = rows['replay_source'].isna() & historical['status'].notna()
        rows.loc[available_status, 'replay_status'] = historical.loc[available_status, 'status']
        rows.loc[use_earlier, 'replay_status'] = 'replicated'
    rows.iloc[0, rows.columns.get_loc('replay_status')] = 'publication_close_anchor'
    returns = rows[['replica_total_return', 'replica_price_return']]
    if returns.iloc[0].notna().any() or not returns.stack().gt(-1).all() or not np.isfinite(returns.stack()).all():
        raise ValueError(f'Invalid daily replica returns for {code}')
    if not rows['dividend_factor'].dropna().gt(0).all() or not np.isfinite(rows['dividend_factor'].dropna()).all():
        raise ValueError(f'Invalid dividend adjustment for {code}')
    rows['adjusted_official_return'] = (1 + rows['official_price_return']) * rows['dividend_factor'] - 1
    for series in ('replica_total', 'adjusted_official'):
        nav = segmented_nav(rows, f'{series}_return', 'official_total_nav', rows['replay_source'].fillna(''))
        rows[f'{series}_segment_anchor'] = nav['anchor']
        rows[f'{series}_segment_nav'] = nav['segment']
        rows[f'{series}_plot_nav'] = nav['plot']
    continuous = rows['replica_total_return'].iloc[1:].notna().cummin()
    rows['replica_total_lifetime_nav'] = (1 + rows['replica_total_return']).where(continuous).cumprod() * 100
    if len(continuous) and continuous.iat[0]:
        rows.iat[0, rows.columns.get_loc('replica_total_lifetime_nav')] = 100
    return rows


def describe(code, rows):
    covered = rows['replica_total_return'].notna().iloc[1:]
    covered_dates = covered.index[covered]
    preceding_gaps = covered.loc[:covered_dates[-1]]
    preceding_gaps = preceding_gaps.index[~preceding_gaps]
    latest_start = preceding_gaps[-1] if len(preceding_gaps) else rows.index[0]
    # The suffix can also contain a change between two independent reconstruction methods.
    latest_anchor = rows.at[covered_dates[-1], 'replica_total_segment_anchor']
    after_stock_cutoff = rows.loc[covered.index, 'replay_status'].eq('after_local_stock_cutoff')
    info = {
        'index_code': code,
        'publication_close': rows.index[0],
        'official_through': rows.index[-1],
        'first_replayed_return': covered_dates[0],
        'last_replayed_return': covered_dates[-1],
        'latest_uninterrupted_return_anchor': latest_start,
        'latest_single_method_anchor': latest_anchor,
        'official_returns': len(covered),
        'replayed_total_returns': int(covered.sum()),
        'replayed_price_returns': int(rows['replica_price_return'].notna().sum()),
        'missing_through_stock_cutoff': int((~covered & ~after_stock_cutoff).sum()),
        'missing_after_stock_cutoff': int((~covered & after_stock_cutoff).sum()),
        'continuous_since_publication': bool(covered.all()),
    }
    gaps = []
    missing = rows.iloc[1:].loc[~covered, 'replay_status']
    groups = ((~covered).ne((~covered).shift()) | rows['replay_status'].iloc[1:].ne(
        rows['replay_status'].iloc[1:].shift())).cumsum()
    for _, gap in missing.groupby(groups):
        gaps.append({'index_code': code, 'first_missing_return': gap.index[0],
                     'last_missing_return': gap.index[-1], 'sessions': len(gap), 'reason': gap.iat[0]})
    return info, gaps


def tracking_error(histories):
    result = []
    for code, rows in histories.items():
        for source in rows['replay_source'].dropna().unique():
            for basis in ('price', 'total'):
                active = (rows[f'replica_{basis}_return'] - rows[f'official_{basis}_return']).where(
                    rows['replay_source'].eq(source))
                observed = active.dropna()
                if observed.empty:
                    continue
                error = {'index_code': code, 'source': source, 'basis': basis, 'first_return': observed.index[0],
                         'last_return': observed.index[-1], 'observed_returns': len(observed),
                         'annualized_tracking_error': observed.std() * np.sqrt(252)}
                for length in (63, 126):
                    rolling = active.rolling(length).std().dropna() * np.sqrt(252)
                    error[f'rolling_{length}_max'] = rolling.max()
                    error[f'rolling_{length}_windows'] = len(rolling)
                result.append(error)
    return pd.DataFrame(result)


def draw(histories, path):
    figure = Figure(figsize=(13, 10), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2).flatten()
    legend = [
        ('official_price_nav', 'Official price', '#606973', '--', 1.05),
        ('official_total_nav', 'Official total return', '#778d7a', '-', 1.05),
        ('adjusted_official_plot_nav', 'Official price + estimated dividends', '#c17025', '-', 1.65),
        ('replica_total_plot_nav', 'Stock-based total-return replay', '#166394', ':', 1.45),
    ]
    for (code, rows), axis in zip(histories.items(), axes):
        for field, label, color, style, width in legend:
            series = rows[field]
            if field.endswith('_plot_nav'):
                anchor = rows[field.replace('_plot_nav', '_segment_anchor')]
                for _, segment in series.groupby(anchor):
                    axis.plot(segment.index, segment, color=color, linestyle=style, linewidth=width,
                              marker='.' if len(segment) == 1 else None)
                axis.plot([], [], label=label, color=color, linestyle=style, linewidth=width)
            else:
                axis.plot(series.index, series, label=label, color=color, linestyle=style, linewidth=width)
        missing = rows.index[1:][rows['replica_total_return'].iloc[1:].isna()]
        axis.plot(missing, np.zeros(len(missing)), '|', color='#b76556',
                  transform=axis.get_xaxis_transform(), markersize=4, clip_on=False, label='Missing replay sessions')
        span = (rows.index[-1] - rows.index[0]).days
        long_history = span > 6 * 366
        axis.xaxis.set_major_locator(YearLocator(3) if long_history else MonthLocator(interval=6))
        axis.xaxis.set_major_formatter(DateFormatter('%Y' if long_history else '%Y-%m'))
        axis.set_title(f'{INDICES[code][0]} ({code})', loc='left', fontweight='bold')
        axis.set_ylabel('NAV (release close = 100)')
        axis.grid(axis='y', color='#d9dfe3', linewidth=.65)
        axis.spines[['top', 'right']].set_visible(False)
    axes[-1].axis('off')
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc='center left', frameon=False, labelspacing=1.25, handlelength=3)
    figure.savefig(path, dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('../Index-Enhance/data/inception/20261125'))
    parser.add_argument('--cache', type=Path, default=Path('data/lifetime_v1'))
    parser.add_argument('--standard', type=Path, default=Path('reports/replication_summary_final/daily_nav.csv'))
    parser.add_argument('--archive-replay', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = pd.read_csv(args.archive / 'index_daily.csv', dtype={'index_code': str},
                         parse_dates=['trade_date'], index_col='trade_date')
    source = source.rename(columns={'price_close': 'official_price_close', 'total_return_close': 'official_total_close'})
    calendar = pd.DatetimeIndex(pd.read_csv(args.archive / 'calendar.csv', parse_dates=['trade_date'])['trade_date'])
    standard = pd.read_csv(args.standard, dtype={'index_code': str}, parse_dates=['trade_date'], index_col='trade_date')
    earlier = pd.read_csv(args.archive / 'replication/daily_nav.csv', dtype={'index_code': str},
                          parse_dates=['trade_date'], index_col='trade_date')
    earlier = earlier.loc[earlier['index_code'].eq('000300'), ['index_code', 'replicated_return', 'status']]
    earlier['source'] = 'index_enhance_archive'
    if args.archive_replay is not None:
        supplement = pd.read_csv(args.archive_replay, dtype={'index_code': str},
                                 parse_dates=['trade_date'], index_col='trade_date')
        earlier = pd.concat([earlier, supplement[earlier.columns]])
    histories, coverage, gaps = {}, [], []
    for code, (_, _, total) in INDICES.items():
        closes = official_closes(source, args.cache, code, total)
        rows = daily_history(code, closes, calendar, standard.loc[standard['index_code'].eq(code)],
                             earlier.loc[earlier['index_code'].eq(code)])
        histories[code] = rows
        info, missing = describe(code, rows)
        coverage.append(info)
        gaps.extend(missing)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, names=['index_code', 'trade_date']).to_csv(args.output / 'daily_nav.csv')
    pd.DataFrame(coverage).to_csv(args.output / 'coverage.csv', index=False)
    pd.DataFrame(gaps).to_csv(args.output / 'gaps.csv', index=False)
    tracking_error(histories).to_csv(args.output / 'tracking_error.csv', index=False)
    draw(histories, args.output / 'nav_comparison.png')


if __name__ == '__main__':
    main()
