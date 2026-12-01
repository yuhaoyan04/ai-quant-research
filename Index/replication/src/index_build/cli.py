"""Run a historical comparison against the publishers' index levels."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from index_build.replication import RULES, attach_capital, build_reviews, calculate
from index_build.sources import BENCHMARK_CODES, capital_archive, digest, load_benchmarks, load_market


def compare(replicated, official, sessions):
    tables = []
    for code, total_code in BENCHMARK_CODES.items():
        simulated = replicated.loc[replicated['index_code'].eq(code)].set_index('trade_date')
        if not simulated.index.equals(sessions[1:]):
            raise ValueError(f'Simulation is missing sessions for {code}')
        levels = pd.DataFrame({'price': official[code], 'total': official[total_code]}).reindex(sessions)
        if levels.isna().any().any():
            missing = levels.index[levels.isna().any(axis=1)].strftime('%Y-%m-%d').tolist()
            raise ValueError(f'Missing provider benchmark data for {code}: {missing}')
        result = simulated.reindex(sessions)
        result['index_code'] = code
        for basis in ('price', 'total'):
            result[f'official_{basis}_close'] = levels[basis]
            result[f'official_{basis}_return'] = levels[basis].pct_change(fill_method=None)
            result[f'{basis}_curve'] = (1 + result[f'{basis}_return'].fillna(0)).cumprod() - 1
            result[f'official_{basis}_curve'] = levels[basis] / levels[basis].iloc[0] - 1
            result[f'{basis}_gap'] = result[f'{basis}_curve'] - result[f'official_{basis}_curve']
        tables.append(result.reset_index(names='trade_date'))
    return pd.concat(tables, ignore_index=True)


def summarize(daily):
    rows = []
    for code, frame in daily.groupby('index_code', sort=False):
        for basis in ('price', 'total'):
            own = frame[f'{basis}_return']
            reference = frame[f'official_{basis}_return']
            active = (own - reference).dropna()
            worst = active.abs().idxmax()
            rows.append({
                'index_code': code, 'basis': basis, 'daily_observations': len(active),
                'replicated_cumulative_return': frame[f'{basis}_curve'].iloc[-1],
                'official_cumulative_return': frame[f'official_{basis}_curve'].iloc[-1],
                'cumulative_difference': frame[f'{basis}_gap'].iloc[-1],
                'daily_correlation': own.corr(reference), 'annual_tracking_error': active.std() * np.sqrt(252),
                'mean_absolute_daily_error': active.abs().mean(), 'worst_day': frame.loc[worst, 'trade_date'],
                'worst_daily_error': active.loc[worst], 'max_missing_weight': frame['missing_weight'].max(),
                'max_unclassified_action_weight': frame['unclassified_action_weight'].max(),
            })
    return pd.DataFrame(rows)


def compare_weights(snapshot, reference):
    keys = ['index_code', 'instrument_id']
    data = snapshot.merge(reference[[*keys, 'official_weight']], on=keys, how='outer', validate='one_to_one')
    data['common'] = data['replica_weight'].notna() & data['official_weight'].notna()
    data[['replica_weight', 'official_weight']] = data[['replica_weight', 'official_weight']].fillna(0)
    data['weight_difference'] = data['replica_weight'] - data['official_weight']
    rows = []
    for code, frame in data.groupby('index_code', sort=False):
        worst = frame['weight_difference'].abs().idxmax()
        rows.append({'index_code': code, 'common_count': int(frame['common'].sum()), 'official_count': RULES[code].count,
                     'official_weight_covered': frame.loc[frame['common'], 'official_weight'].sum(),
                     'active_share': frame['weight_difference'].abs().sum() / 2,
                     'largest_difference_stock': frame.loc[worst, 'instrument_id'],
                     'largest_weight_difference': frame.loc[worst, 'weight_difference']})
    return data, pd.DataFrame(rows)


def plot(daily, output):
    labels = ['Replica price', 'Official price', 'Replica total return', 'Official total return']
    figure = Figure(figsize=(12, 10), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(4, 2, sharex=True, gridspec_kw={'width_ratios': [1.6, 1]})
    for (code, frame), (curve, gap) in zip(daily.groupby('index_code', sort=False), axes, strict=True):
        dates = frame['trade_date']
        for label, column, color, line in zip(labels,
                ['price_curve', 'official_price_curve', 'total_curve', 'official_total_curve'],
                ['#155ea4', '#155ea4', '#b85a15', '#b85a15'], ['-', '--', '-', '--'], strict=True):
            curve.plot(dates, frame[column] * 100, label=label, color=color, linestyle=line, linewidth=1.35)
        for basis, color in [('price', '#155ea4'), ('total', '#b85a15')]:
            gap.plot(dates, frame[f'{basis}_gap'] * 100, color=color, linewidth=1.35)
        curve.set_title(f'{RULES[code].label} ({code})', loc='left', fontweight='bold')
        gap.set_title('Replica minus official', loc='left')
        curve.set_ylabel('Return (%)')
        gap.set_ylabel('Difference (pp)')
        for axis in (curve, gap):
            axis.axhline(0, color='#77818d', linewidth=.65)
            axis.grid(axis='y', alpha=.20)
            axis.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(ncol=2, loc='upper left', frameon=False, fontsize=8)
    axes[-1, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    for _, gap in axes:
        gap.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    figure.suptitle('A-share index replication | daily cumulative returns', fontweight='bold', fontsize=15)
    figure.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_rebuilt_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--output', type=Path, default=Path('reports/replication_v1'))
    parser.add_argument('--weight-snapshot', type=Path, help='optional dated CSV of official weights for ex-post audit')
    parser.add_argument('--start', type=pd.Timestamp, default=pd.Timestamp('2023-12-11'), help='first return date')
    parser.add_argument('--end', type=pd.Timestamp, default=pd.Timestamp('2026-11-25'))
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.start >= args.end:
        parser.error('start must be before end')
    if args.output.exists():
        parser.error('choose a new output directory')

    print('Reading upstream A-share bars and public capital records', flush=True)
    records, capital_source = capital_archive(args.cache)
    market, stock_hash = load_market(args.stocks, args.start.year - 2, args.end)
    market = attach_capital(market, records)
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    anchor = sessions[sessions < args.start][-1]
    comparable = sessions[(sessions >= anchor) & (sessions <= args.end)]
    if len(comparable) < 3 or comparable[-1] != args.end:
        parser.error('end must be a covered A-share session and the range must include at least two returns')
    official, benchmark_sources = load_benchmarks(args.cache, anchor, args.end)
    reviews = build_reviews(market, sessions, comparable[1], args.end)
    weight_reference, audit_date = None, None
    if args.weight_snapshot:
        weight_reference = pd.read_csv(args.weight_snapshot, dtype={'index_code': str}, parse_dates=['trade_date'])
        counts = weight_reference.groupby('index_code')['instrument_id'].size().to_dict()
        sums = weight_reference.groupby('index_code')['official_weight'].sum()
        if (weight_reference['trade_date'].nunique() != 1 or counts != {code: r.count for code, r in RULES.items()}
                or not weight_reference['official_weight'].gt(0).all() or not np.allclose(sums, 1)
                or weight_reference.duplicated(['index_code', 'instrument_id']).any()):
            parser.error('weight snapshot must contain positive, normalized official weights for all four indices on one date')
        audit_date = weight_reference['trade_date'].iloc[0]
        if audit_date not in comparable[1:]:
            parser.error('weight audit date must be within the comparison period')
    print('Calculating both daily return bases', flush=True)
    replicated, snapshot = calculate(market, reviews, sessions, anchor, args.end, audit_date)
    daily = compare(replicated, official, comparable)
    summary = summarize(daily)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.replication-', dir=args.output.parent) as temp:
        stage = Path(temp)
        daily.to_csv(stage / 'daily.csv', index=False)
        summary.to_csv(stage / 'metrics.csv', index=False)
        reviews.to_csv(stage / 'reviews.csv', index=False)
        plot(daily, stage / 'comparison.png')
        manifest = {
            'anchor': str(anchor.date()), 'through': str(args.end.date()),
            'stock_manifest_sha256': stock_hash, 'benchmarks': benchmark_sources,
            'capital': capital_source, 'returns_per_index': len(comparable) - 1,
            'warmup_review': str(reviews['effective_date'].min().date()),
        }
        if weight_reference is not None:
            weight_rows, weight_metrics = compare_weights(snapshot, weight_reference)
            weight_rows.to_csv(stage / 'weight_comparison.csv', index=False)
            weight_metrics.to_csv(stage / 'weight_metrics.csv', index=False)
            manifest['official_weight_audit'] = {
                'date': str(audit_date.date()), 'sha256': digest(args.weight_snapshot),
            }
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        args.output.mkdir()
        try:
            for artifact in sorted(stage.iterdir(), key=lambda path: path.name == 'manifest.json'):
                shutil.copyfile(artifact, args.output / artifact.name)
        except BaseException:
            shutil.rmtree(args.output)
            raise
    print(summary[['index_code', 'basis', 'daily_correlation', 'annual_tracking_error',
                   'cumulative_difference']].to_string(index=False), flush=True)
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
