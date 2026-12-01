"""Replay an official CSI closing-weight snapshot with local stock prices."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from index_build.broad_inputs import COUNTS, TOTAL
from index_build.broad_replay import official_daily
from index_build.csi1000_history import CODE, Update, audit_tools, chart, replay, report_outputs, required_prices
from index_build.sources import digest


def read_snapshot(path, count):
    rows = pd.read_csv(path, dtype={'as_of': str, 'instrument_id': str})
    if (len(rows) != count or rows['as_of'].isna().any() or rows['as_of'].nunique() != 1
            or not rows['instrument_id'].str.fullmatch(r'(sh|sz)\.\d{6}', na=False).all()):
        raise ValueError(f'Invalid CSI snapshot in {path}')
    return rows.set_index('instrument_id', verify_integrity=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-code', choices=[CODE, *COUNTS], default=CODE)
    parser.add_argument('--snapshot', type=Path, required=True, help='Parsed official weights.csv and constituents.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=Path('../Index-Enhance/data/inception/20261125'))
    parser.add_argument('--audit-scripts', type=Path, default=Path('../Index-Enhance/scripts'))
    parser.add_argument('--stocks', type=Path, default=Path('../A-Share/data/processed/daily_qfq_rebuilt_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--benchmark-cache', type=Path, default=Path('data/broad_v1'))
    args = parser.parse_args()

    code = args.index_code
    count = 1000 if code == CODE else COUNTS[code]
    weights_path, members_path = (args.snapshot / name for name in ('weights.csv', 'constituents.csv'))
    weights, members = read_snapshot(weights_path, count), read_snapshot(members_path, count)
    anchor, membership_date = weights['as_of'].iat[0], members['as_of'].iat[0]
    raw = weights['official_weight_pct']
    if not raw.gt(0).all() or abs(raw.sum() - 100) > count * .0005 + .005:
        raise ValueError('Invalid official percentage weights')
    if membership_date < anchor or not weights.index.difference(members.index).empty:
        raise ValueError('The two dated official baskets disagree. Apply the intervening notices explicitly.')
    normalized = raw / raw.sum()

    audit, accounting = audit_tools(args.audit_scripts)
    index, _, _, sessions = audit.input_data(args.archive)
    if code == CODE:
        official = index.loc[index['index_code'].eq(code)].copy()
        total_code = 'H00852'
        benchmark_inputs = [args.archive / 'index_daily.csv']
    else:
        official = official_daily(args.benchmark_cache, code)
        total_code = TOTAL[code]
        benchmark_inputs = [args.benchmark_cache / f'{ticker}.json' for ticker in (code, total_code)]
    last_session = index.loc[index['index_code'].eq(CODE), 'trade_date'].max()
    official = official.loc[official['trade_date'].between(anchor, last_session)].copy()
    dates = official['trade_date'].tolist()
    if len(dates) < 3 or dates[0] != anchor or dates[-1] > membership_date:
        raise ValueError('The local evaluation window must lie between the two official snapshot dates')
    if dates != sessions.loc[sessions.between(anchor, last_session)].tolist():
        raise ValueError(f'Incomplete benchmark after initial anchor for {code}')
    official.loc[official['trade_date'].eq(anchor), ['price_daily_return', 'total_return_daily_return']] = float('nan')

    label = 'official_close'
    initial = Update(anchor, anchor, normalized.index, 'initial_close', normalized)
    required = required_prices(dates, {label: [initial]}, code=code)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        audit.audit_prices(args.archive, args.stocks, folder, required, sessions)
        panel = accounting.read_price_panels(folder)
    prices = {(snapshot, day): rows.set_index('instrument_id', verify_integrity=True)[accounting.RETURN_COLUMNS]
              for (snapshot, day), rows in panel.groupby(['weight_as_of', 'trade_date'], sort=False)}
    events = pd.DataFrame({'terminal_price': pd.Series(dtype=float), 'effective_date': pd.Series(dtype=str)})
    local, _ = replay(label, dates, [initial], prices, accounting.capital_events(args.cache), {}, events, accounting)
    daily, metrics = report_outputs(local, official)
    if not metrics['returns'].eq(len(dates) - 1).all():
        raise ValueError(f'CSI {code} replay has a gap')

    args.output.mkdir(parents=True)
    weights.assign(benchmark_weight=normalized).to_csv(args.output / 'anchor_weights.csv')
    daily.to_csv(args.output / 'daily.csv', index=False)
    metrics.to_csv(args.output / 'metrics.csv', index=False)
    chart(daily, args.output / 'comparison.png', official_label=f'Official {total_code}')
    inputs = [weights_path, members_path, *benchmark_inputs, args.archive / 'calendar.csv',
              args.stocks / 'manifest.json', args.cache / 'gbbq.zip']
    provenance = args.snapshot / 'source.json'
    if provenance.is_file():
        inputs.append(provenance)
    manifest = {'index_code': code, 'weight_as_of': anchor, 'constituents_as_of': membership_date,
                'latest_replayed_date': dates[-1], 'common_constituents': len(weights.index.intersection(members.index)),
                'raw_weight_sum_pct': float(raw.sum()), 'between_snapshots_membership': 'held constant',
                'inputs_sha256': {str(path): digest(path) for path in inputs}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(metrics.to_string(index=False))


if __name__ == '__main__':
    main()
