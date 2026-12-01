"""Replay early CSI 500 and CSI 800 total returns from dated closing baskets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from index_build.broad_inputs import csv_snapshot, instrument, validate_snapshots
from index_build.csi1000_history import audit_tools


METHOD = 'dolt_snapshot_replay'
ARCHIVE_MAX_AGE_DAYS = 45


def crosscheck_600387(cache, minutes_path, sessions, actions):
    """Restore closes from two independent daily feeds and documented suspensions."""
    raw = json.loads((cache / 'tencent-600387-raw.response').read_bytes())['data']['sh600387']['day']
    tencent = pd.Series({day[0]: float(day[2]) for day in raw}, name='tencent')
    sina = pd.read_json(cache / 'sina-600387-decoded.json', convert_dates=False)
    sina['trade_date'] = sina['date'].str[:10]
    sina = sina.set_index('trade_date', verify_integrity=True)
    dates = pd.Index(sessions[sessions.between('2014-04-02', '2015-12-31')], name='trade_date')
    quotes = sina[['close', 'volume']].join(tencent).reindex(dates)
    halted = (dates.to_series().between('2015-06-02', '2015-06-29')
              | dates.to_series().between('2015-07-08', '2015-07-10'))
    traded = quotes[['close', 'tencent']].gt(0).all(axis=1)
    if not traded.eq(~halted).all() or not quotes.loc[halted, ['close', 'tencent']].isna().all().all():
        raise ValueError('600387 daily archives disagree with the suspension periods')
    quotes['evidence'] = 'Sina and Tencent daily closing prices'
    disputes = traded & (quotes['close'] - quotes['tencent']).abs().gt(.001)
    for day in dates[disputes]:
        stamp = pd.Timestamp(day)
        minutes = pd.read_parquet(minutes_path, filters=[
            ('timestamp', '>=', stamp), ('timestamp', '<', stamp + pd.Timedelta(days=1)),
        ])
        last_minute = minutes.loc[minutes['timestamp'].eq(stamp + pd.Timedelta(hours=15))]
        if (len(last_minute) != 1 or not last_minute['volume'].gt(0).all()
                or minutes['volume'].sum() != quotes.at[day, 'volume']):
            raise ValueError(f'600387 has no complete closing-minute check on {day}')
        closing_vwap = (last_minute['turnover'] / last_minute['volume']).round(2).iat[0]
        if abs(closing_vwap - quotes.at[day, 'close']) > .001:
            raise ValueError(f'600387 closing-minute price disagrees on {day}')
        quotes.at[day, 'evidence'] = 'Sina daily close and Shanghai last-minute VWAP'
    quotes.loc[halted, 'evidence'] = 'Issuer suspension notices and both daily archives'
    quotes['close'] = quotes['close'].ffill()
    quotes['pre_close'] = quotes['close'].shift()
    dividends = {}
    for day, events in actions.items():
        if day in dates and 'sh.600387' in events.index:
            event = events.loc['sh.600387']
            if event['bonus'] != 0 or event['rights'] != 0 or halted.at[day]:
                raise ValueError(f'Unexpected 600387 capital action on {day}')
            dividends[day] = round(event['cash'], 2)
    if dividends != {'2014-07-11': .06, '2015-07-14': .10}:
        raise ValueError('600387 dividend events disagree with the issuer notices')
    for day, cash in dividends.items():
        quotes.at[day, 'pre_close'] -= cash
    quotes['qfq_return_1d'] = quotes['close'] / quotes['pre_close'] - 1
    quotes['price_audit_status'] = np.where(halted, 'documented_suspension', 'legacy_proportional_link_verified')
    columns = ['close', 'pre_close', 'qfq_return_1d', 'price_audit_status', 'evidence']
    return quotes.iloc[1:][columns].assign(instrument_id='sh.600387').reset_index()


def load_snapshots(cache, sessions, cutoffs):
    frames = []
    for code, cutoff in cutoffs.items():
        for path in sorted(cache.glob(f'dolt-{code}-*.json')):
            result = json.loads(path.read_bytes())
            for row in result['rows']:
                date = row['trade_date']
                if 'data' not in row or date > cutoff or date not in sessions:
                    continue
                pairs = json.loads(row['data'])
                if len(pairs) != int(row['n']):
                    raise ValueError(f'Unexpected number of weights in {path} for {date}')
                frame = csv_snapshot([(instrument(symbol), value) for symbol, value in pairs],
                                     code, date, 'DoltHub close archive')
                frames.append(frame.assign(file=path.name))
    return validate_snapshots(pd.concat(frames, ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('../Index-Enhance/data/inception/20261125'))
    parser.add_argument('--audit-scripts', type=Path, default=Path('../Index-Enhance/scripts'))
    parser.add_argument('--stocks', type=Path, default=Path('../A-Share/data/processed/daily_qfq_rebuilt_v1'))
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/lifetime_v1'))
    parser.add_argument('--daily', type=Path, default=Path('reports/lifetime_v1/daily_nav.csv'))
    parser.add_argument('--minute-600387', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    # Stop at the anchor of the better-documented replay already available for both indices.
    cutoffs = {'000905': '2024-01-31', '000906': '2024-01-31'}
    sessions = pd.read_csv(args.archive / 'calendar.csv', dtype=str)['trade_date']
    weights, checks = load_snapshots(args.cache, set(sessions), cutoffs)
    benchmark = pd.read_csv(args.daily, dtype={'index_code': str, 'trade_date': str})
    audit, accounting = audit_tools(args.audit_scripts)
    actions = accounting.capital_events(args.capital)
    repair = None
    if args.minute_600387 is not None:
        repair = crosscheck_600387(args.cache, args.minute_600387, sessions, actions)
    results, diagnostics = [], []
    for code, cutoff in cutoffs.items():
        anchors = weights.loc[weights['index_code'].eq(code)].copy()
        if anchors.empty:
            raise ValueError(f'No valid archived closing baskets for {code}')
        days = benchmark.loc[benchmark['index_code'].eq(code)
                             & benchmark['trade_date'].between(anchors['weight_as_of'].min(), cutoff)].copy()
        days = days.rename(columns={'official_total_return': 'total_return_daily_return',
                                    'official_total_nav': 'total_return_rebased_100'})
        days.iloc[0, days.columns.get_loc('total_return_daily_return')] = float('nan')
        plan = accounting.observed_schedule(anchors, sessions, days)
        needed = audit.required_prices(days, plan, anchors, sessions)
        print(f'{code}: auditing {len(needed):,} daily equity observations', flush=True)
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            audit.audit_prices(args.archive, args.stocks, folder, needed, sessions)
            prices = accounting.read_price_panels(folder)
        if repair is not None:
            fields = ['close', 'pre_close', 'qfq_return_1d', 'price_audit_status']
            missing = prices['instrument_id'].eq('sh.600387') & prices['price_audit_status'].eq('price_missing')
            keys = ['trade_date', 'instrument_id']
            filled = prices.loc[missing, keys].join(repair.set_index(keys)[fields], on=keys, validate='many_to_one')
            filled = filled.loc[filled['close'].notna(), fields]
            prices.loc[filled.index, fields] = filled
        daily, issues = accounting.replicate(days, plan, anchors, prices, reconcile_observed=True, actions=actions)
        age = pd.to_datetime(daily['trade_date']) - pd.to_datetime(daily['weight_used_as_of'])
        stale = age.dt.days.gt(ARCHIVE_MAX_AGE_DAYS)
        daily.loc[stale, 'status'] = 'stale_closing_weight_snapshot'
        daily.loc[stale, ['replicated_return', 'daily_difference_bp']] = float('nan')
        # The report compounds accepted daily returns itself and exposes gaps.
        daily = daily.drop(columns=['replicated_nav', 'new_segment_anchor_nav', 'replication_segment'])
        results.append(daily.assign(source=METHOD))
        diagnostics.append(issues)
        print(f'{code}: {daily["replicated_return"].count():,} historical returns', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(results, ignore_index=True).to_csv(args.output / 'archive_replay.csv', index=False)
    pd.concat(diagnostics, ignore_index=True).to_csv(args.output / 'archive_price_gaps.csv', index=False)
    checks.to_csv(args.output / 'archive_weight_checks.csv', index=False)
    if repair is not None:
        repair.to_csv(args.output / 'equity_repair_600387.csv', index=False)


if __name__ == '__main__':
    main()
