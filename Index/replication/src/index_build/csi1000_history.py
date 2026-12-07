"""Replay CSI 1000 from archived closing weights and dated constituent changes."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from index_build.replication import banded_shares
from index_build.sources import capital_archive, digest


CODE = '000852'
START = '2014-10-31'
EXPERIMENTS = ('snapshot_events', 'review_events')


@dataclass(frozen=True)
class Update:
    day: str
    prior: str
    members: pd.Index
    source: str
    close_weights: pd.Series | None = None


def audit_tools(script_dir):
    sys.path.insert(0, str(script_dir.resolve()))
    try:
        import check_historical_inputs as prices
        import replicate_index_nav as accounting
    finally:
        sys.path.pop(0)
    return prices, accounting


def load_event_inputs(archive, event_path):
    regular = pd.read_parquet(archive / 'replication/official_regular_review_membership_checked.parquet',
                              filters=[('index_code', '=', CODE)])
    coverage = pd.read_csv(archive / 'replication/official_regular_review_coverage.csv', dtype=str)
    coverage = coverage.loc[coverage['index_code'].eq(CODE)].set_index('effective_date', verify_integrity=True)
    reviews = {}
    for day, rows in regular.groupby('effective_date'):
        if len(rows) != 1000 or not coverage.loc[day, 'announcement_date'] < day:
            raise ValueError(f'Invalid reviewed basket for {day}')
        reviews[day] = pd.Index(rows['instrument_id'])
    temporary = pd.read_csv(event_path, dtype={'index_code': str, 'notice_id': str})
    if not temporary['effective_date'].is_unique or not temporary['index_code'].eq(CODE).all():
        raise ValueError('Expected distinct CSI 1000 temporary events')
    for event in temporary.itertuples(index=False):
        folder = event_path.parent / 'csi1000_events'
        notice, attachment = folder / f'{event.notice_id}.json', folder / f'{event.notice_id}.xlsx'
        if digest(notice) != event.notice_sha256 or digest(attachment) != event.attachment_sha256:
            raise ValueError(f'Archived evidence changed for {event.notice_id}')
        data = json.loads(notice.read_bytes())['data']
        year, month, day = map(int, event.notice_close_date.split('-'))
        if (data['publishDate'] != event.published_date or event.published_date > event.notice_close_date
                or f'{year}年{month}月{day}日收市后' not in data['content']):
            raise ValueError(f'Temporary adjustment date disagrees with notice {event.notice_id}')
    return reviews, coverage, temporary


def schedule(dates, weights, reviewed, temporary):
    by_date = {day: group.set_index('instrument_id', verify_integrity=True)['normalized_benchmark_weight']
               for day, group in weights.groupby('weight_as_of')}
    temporary = {day: group for day, group in temporary.groupby('effective_date')}
    members = by_date[dates[0]].index
    updates = [Update(dates[0], dates[0], members, 'initial_close', by_date[dates[0]])]
    for prior, day in zip(dates[:-1], dates[1:], strict=True):
        if day in temporary:
            event = temporary[day]
            removed, added = pd.Index(event['outgoing']), pd.Index(event['incoming'])
            if (not removed.difference(members).empty or not added.intersection(members).empty
                    or not event['notice_close_date'].eq(prior).all()):
                raise ValueError(f'Temporary event disagrees with holdings on {day}')
            members = members.difference(removed, sort=False).append(added)
            updates.append(Update(day, prior, members, 'temporary_event'))
        elif day in reviewed:
            members = reviewed[day]
            updates.append(Update(day, prior, members, 'regular_review'))
        elif prior in by_date and prior != dates[0]:
            members = by_date[prior].index
            updates.append(Update(day, prior, members, 'archived_close', by_date[prior]))
    return updates


def required_prices(dates, schedules, *, code=CODE):
    parts = []
    dates = pd.Index(dates)
    for updates in schedules.values():
        next_updates = updates[1:] + [None]
        for update, following in zip(updates, next_updates, strict=True):
            start = dates.get_loc(update.prior)
            stop = dates.get_loc(following.day) if following else len(dates)
            days = dates[start:stop]
            parts.append(pd.DataFrame({'index_code': code, 'weight_as_of': update.day,
                                       'trade_date': np.repeat(days, len(update.members)),
                                       'instrument_id': np.tile(update.members, len(days))}))
    return pd.concat(parts, ignore_index=True).drop_duplicates(ignore_index=True)


def capital_values(cache, stocks, updates):
    records, capital_source = capital_archive(cache)
    events = records.loc[records['category'].isin([2, 3, 4, 5, 7, 8, 9, 10])].copy()
    events['instrument_id'] = events['market'].map({0: 'sz.', 1: 'sh.'}) + events['code']
    events['trade_date'] = pd.to_datetime(events['datetime'].astype(str), format='%Y%m%d', errors='coerce')
    keys = ['trade_date', 'instrument_id']
    events = events.loc[events['peigu_houzongguben'].gt(0)].dropna(subset=keys).drop_duplicates(keys, keep='last')
    requested = pd.concat([pd.DataFrame({'trade_date': pd.Timestamp(u.prior), 'instrument_id': u.members})
                           for u in updates if u.close_weights is None], ignore_index=True).drop_duplicates(keys)
    requested['trade_date'] = requested['trade_date'].astype('datetime64[ns]')
    values = pd.merge_asof(requested.sort_values(keys), events.sort_values(keys), on='trade_date', by='instrument_id')
    circulating = values['songgu_qianzongguben'].where(values['songgu_qianzongguben'].gt(0))
    values['shares'] = banded_shares(circulating, values['peigu_houzongguben']) * 10_000
    missing = values.loc[values['shares'].isna(), keys]
    for year in missing['trade_date'].dt.year.unique():
        group = missing.loc[missing['trade_date'].dt.year.eq(year)]
        raw = pd.read_parquet(stocks / 'daily' / f'year={year}' / 'data.parquet',
                              columns=[*keys, 'float_shares_est'], filters=[
                                  ('instrument_id', 'in', group['instrument_id'].unique().tolist()),
                                  ('trade_date', 'in', group['trade_date'].dt.date.unique().tolist()),
                                  ('canonical_security_day', '=', True),
                              ])
        raw['trade_date'] = pd.to_datetime(raw['trade_date']).astype('datetime64[ns]')
        extra = raw.dropna(subset='float_shares_est').set_index(keys, verify_integrity=True)['float_shares_est']
        values = values.set_index(keys)
        values['shares'] = values['shares'].fillna(extra)
        values = values.reset_index()
    values['trade_date'] = values['trade_date'].dt.strftime('%Y-%m-%d')
    return {day: rows.set_index('instrument_id')['shares'] for day, rows in values.groupby('trade_date')}, capital_source


def open_target(update, holding, prior_close, proxy_shares):
    if update.close_weights is not None:
        return update.close_weights.copy()
    continuing = update.members.intersection(holding.index)
    newcomers = update.members.difference(continuing)
    proxy_value = proxy_shares * prior_close
    history = proxy_value.reindex(continuing)
    scale = (holding.reindex(continuing) / history.where(history.gt(0))).median()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'Cannot scale historical shares on {update.day}')
    newcomer_values = proxy_value.reindex(newcomers) * scale
    target = pd.concat([holding.loc[continuing], newcomer_values]).reindex(update.members)
    if not np.isfinite(target).all() or not target.gt(0).all():
        missing = target.index[~(np.isfinite(target) & target.gt(0))].tolist()
        raise ValueError(f'Invalid opening weights on {update.day}: {missing}')
    return target / target.sum()


def delisting_loss(holding, last_close, event):
    previous = last_close.get(event['outgoing'], np.nan)
    terminal = event['terminal_price']
    if not 0 < terminal <= previous or event['outgoing'] not in holding.index:
        raise ValueError(f'Delisting valuation lacks audited holdings for {event["outgoing"]}')
    return float(holding.loc[event['outgoing']] * (terminal / previous - 1))


def replay(label, dates, updates, prices, actions, capital, temporary, accounting, *, review_cap=None,
           book_observer=None):
    book, last_close, anchor = None, pd.Series(dtype=float), None
    rows, targets = [], []
    updates = {update.day: update for update in updates}
    with_prices = temporary.loc[temporary['terminal_price'].notna()]
    terminal_events = {day: group.to_dict('records') for day, group in with_prices.groupby('effective_date')}
    for day in dates:
        update = updates.get(day)
        loss = sum(delisting_loss(book, last_close, event) for event in terminal_events.get(day, []))
        if update is not None:
            anchor = day
            before = prices[(anchor, update.prior)]['close'].reindex(update.members).astype(float)
            last_close = before.where(before.gt(0)).combine_first(last_close).reindex(update.members)
            book = open_target(update, book, last_close, capital.get(update.prior))
            if review_cap is not None and update.source == 'regular_review':
                book = review_cap(book)
            targets.append(book.rename('target_weight').rename_axis('instrument_id').reset_index().assign(
                effective_date=day, reference_date=update.prior, source=update.source, variant=label,
            ))
        if day == dates[0]:
            rows.append((day, label, np.nan, np.nan, anchor, 'initial_close', len(book), 0))
            if book_observer is not None:
                book_observer(day, book.copy(), 'close')
            continue
        if book_observer is not None:
            book_observer(day, book.copy(), 'reference_close')
        window = prices[(anchor, day)].reindex(book.index)
        returns, statuses, _ = accounting.constituent_returns(window, book.index)
        closes = window['close'].astype(float).where(window['close'].gt(0))
        valid = np.isfinite(returns) & returns.gt(-1)
        if not valid.all():
            raise ValueError(f'{label} {day}: unauditable holdings {statuses.loc[~valid].to_dict()}')
        events = actions.get(day)
        total_base = accounting.opening_base(window, last_close, events, book.index)
        price_base = total_base.copy()
        if events is not None:
            event = events.reindex(book.index)
            shares = 1 + event['bonus'] + event['rights']
            opening_reference = window['pre_close'].astype(float)
            expected = (last_close - event['cash'] + event['rights_proceeds']) / shares
            tolerance = np.where((event['cash'] > 0) & shares.eq(1), np.maximum(.011, event['cash'] * .02), .011)
            cash = event['cash'].gt(0) & last_close.gt(0) & opening_reference.gt(0) & (opening_reference - expected).abs().le(tolerance)
            price_base.loc[cash] += (event['cash'] / last_close).loc[cash]
        closing = book * total_base * (1 + returns)
        total_value = closing.sum()
        price_return = (1 + loss) * total_value / book.dot(price_base) - 1
        total_return = (1 + loss) * total_value / book.dot(total_base) - 1
        book = closing / total_value
        last_close = closes.combine_first(last_close).reindex(book.index)
        if book_observer is not None:
            book_observer(day, book.copy(), 'close')
        rows.append((day, label, price_return, total_return, anchor, update.source if update else 'drift',
                     len(book), loss))
    columns = ['trade_date', 'variant', 'price_return', 'total_return', 'last_update', 'update_type', 'members', 'delisting_loss']
    return pd.DataFrame(rows, columns=columns), pd.concat(targets, ignore_index=True)


def report_outputs(daily, official):
    reference = official[['trade_date', 'price_daily_return', 'total_return_daily_return']].rename(
        columns={'price_daily_return': 'official_price_return', 'total_return_daily_return': 'official_total_return'},
    )
    daily = daily.merge(reference, on='trade_date', validate='many_to_one')
    records = []
    for basis in ('price', 'total'):
        own, expected = f'{basis}_return', f'official_{basis}_return'
        daily[f'{basis}_active'] = daily[own] - daily[expected]
        for source, target in ((own, f'{basis}_nav'), (expected, f'official_{basis}_nav')):
            daily[target] = daily[source].fillna(0).add(1).groupby(daily['variant']).cumprod() * 100
        for variant, rows in daily.groupby('variant', sort=False):
            gap = rows[f'{basis}_active'].dropna()
            records.append({'variant': variant, 'basis': basis, 'returns': len(gap),
                            'annual_tracking_error': gap.std() * np.sqrt(252), 'mean_abs_daily_bp': gap.abs().mean() * 1e4,
                            'max_abs_daily_bp': gap.abs().max() * 1e4, 'worst_day': rows.loc[gap.abs().idxmax(), 'trade_date'],
                            'cumulative_gap_pp': rows[f'{basis}_nav'].iat[-1] - rows[f'official_{basis}_nav'].iat[-1]})
    return daily, pd.DataFrame(records)


def event_checks(temporary, weights, schedules, daily):
    dates = sorted(weights['weight_as_of'].unique())
    checks = []
    for event in temporary.itertuples(index=False):
        before = max(day for day in dates if day < event.effective_date)
        after = min(day for day in dates if day >= event.effective_date)
        observed = set(weights.loc[weights['weight_as_of'].eq(after), 'instrument_id'])
        for label, updates in schedules.items():
            latest = [update for update in updates if update.day <= after][-1]
            row = daily.loc[daily['variant'].eq(label) & daily['trade_date'].eq(event.effective_date)].iloc[0]
            without_terminal = (1 + row['total_return']) / (1 + row['delisting_loss']) - 1
            checks.append({'variant': label, 'effective_date': event.effective_date, 'notice_id': event.notice_id,
                           'outgoing': event.outgoing, 'incoming': event.incoming, 'prior_snapshot': before,
                           'next_snapshot': after, 'next_snapshot_overlap': len(observed.intersection(latest.members)),
                           'delisting_loss_bp': row['delisting_loss'] * 10_000,
                           'active_total_bp': row['total_active'] * 10_000,
                           'active_total_without_terminal_bp': (without_terminal - row['official_total_return']) * 10_000})
    return pd.DataFrame(checks)


def chart(daily, path, *, official_label='Official H00852'):
    figure = Figure(figsize=(11, 6), layout='constrained')
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(2, 1, sharex=True)
    benchmark = daily.drop_duplicates('trade_date')
    top.plot(pd.to_datetime(benchmark['trade_date']), benchmark['official_total_nav'], color='black', label=official_label)
    for label, rows in daily.groupby('variant', sort=False):
        dates = pd.to_datetime(rows['trade_date'])
        top.plot(dates, rows['total_nav'], linewidth=1, label=label)
        bottom.plot(dates, rows['total_nav'] - rows['official_total_nav'], linewidth=1, label=label)
    top.legend(frameon=False)
    top.set_ylabel('Total-return NAV')
    bottom.set_ylabel('Cumulative gap (pp)')
    for axis in (top, bottom):
        axis.grid(alpha=.22)
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('../enhancement/data/inception/20261125'))
    parser.add_argument('--audit-scripts', type=Path, default=Path('../enhancement/scripts'))
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_rebuilt_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--events', type=Path, default=Path('data/benchmark_v1/csi1000_temporary_events.csv'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not (args.cache / 'gbbq.zip').is_file():
        parser.error('choose a new output directory and provide the historical capital archive')

    audit, accounting = audit_tools(args.audit_scripts)
    index, old_schedule, weights, sessions = audit.input_data(args.archive)
    index, _ = audit.maintenance_scope(index, old_schedule)
    official = index.loc[index['index_code'].eq(CODE)].copy()
    dates = official['trade_date'].tolist()
    if dates[0] != START:
        raise ValueError('Unexpected CSI 1000 close anchor')
    weights = weights.loc[weights['index_code'].eq(CODE) & weights['weight_as_of'].isin(dates)]
    reviewed, coverage, temporary = load_event_inputs(args.archive, args.events)
    if not set(temporary['effective_date']) <= set(dates[1:]):
        raise ValueError('A temporary adjustment falls outside the replay calendar')
    schedules = {EXPERIMENTS[0]: schedule(dates, weights, {}, temporary),
                 EXPERIMENTS[1]: schedule(dates, weights, reviewed, temporary)}
    print('Preparing audited constituent prices', flush=True)
    required = required_prices(dates, schedules)
    with TemporaryDirectory() as temporary_directory:
        folder = Path(temporary_directory)
        audit.audit_prices(args.archive, args.stocks, folder, required, sessions)
        panel = accounting.read_price_panels(folder)
    windows = {(anchor, day): rows.set_index('instrument_id', verify_integrity=True)[accounting.RETURN_COLUMNS]
               for (anchor, day), rows in panel.groupby(['weight_as_of', 'trade_date'], sort=False)}
    del panel, required
    capital, capital_source = capital_values(args.cache, args.stocks, schedules[EXPERIMENTS[1]])
    actions = accounting.capital_events(args.cache)
    print('Replaying index baskets', flush=True)
    results = [replay(label, dates, group, windows, actions, capital, temporary, accounting) for label, group in schedules.items()]
    daily, metrics = report_outputs(pd.concat([result for result, _ in results], ignore_index=True), official)
    targets = pd.concat([book for _, book in results], ignore_index=True)
    comparisons = []
    for variant, group in schedules.items():
        by_day = {update.day: update.members for update in group}
        active = None
        for day in dates:
            active = by_day.get(day, active)
            if day in reviewed:
                overlap = len(reviewed[day].intersection(active))
                comparisons.append({'effective_date': day, 'variant': variant, 'overlap': overlap,
                                    'official_members': len(reviewed[day])})
    schedule_checks = pd.DataFrame(comparisons)
    acceptance = schedule_checks.groupby('variant').agg(reviews_checked=('overlap', 'size'),
                                                        mean_overlap=('overlap', 'mean'), min_overlap=('overlap', 'min'))
    tracking = metrics.pivot(index='variant', columns='basis', values='annual_tracking_error').add_suffix('_tracking_error')
    acceptance = acceptance.join(tracking).assign(expected_returns=len(dates) - 1)
    acceptance['pass_on_checked_dates'] = (acceptance['mean_overlap'].ge(950)
                                           & acceptance[['price_tracking_error', 'total_tracking_error']].le(.01).all(axis=1))
    events = event_checks(temporary, weights, schedules, daily)
    review_coverage = coverage[['notice_id', 'announcement_date', 'prior_snapshot_date',
                                'post_effective_snapshot_date', 'effective_date_close_weights_observed',
                                'membership_replay_matches_observed_snapshot']].reset_index()
    review_coverage['applied_review_membership'] = review_coverage['effective_date'].isin(reviewed)
    legacy_path = args.archive / 'replication/daily_nav.csv'
    legacy = pd.read_csv(legacy_path, dtype={'index_code': str}).query('index_code == @CODE')
    old_gaps = legacy.loc[legacy['official_total_return'].notna() & legacy['replicated_return'].isna(), 'trade_date']
    gaps = daily.loc[daily['trade_date'].isin(old_gaps)].copy()
    if not metrics['returns'].eq(len(dates) - 1).all() or not gaps[['price_return', 'total_return']].notna().all().all():
        raise ValueError('History replay is incomplete')
    args.output.mkdir(parents=True)
    for frame, name in ((daily, 'daily'), (metrics, 'metrics'), (schedule_checks, 'review_overlap'),
                        (gaps, 'recovered_sessions'), (events, 'temporary_event_checks'),
                        (review_coverage, 'regular_review_coverage'), (acceptance.reset_index(), 'acceptance')):
        frame.to_csv(args.output / f'{name}.csv', index=False)
    targets.to_parquet(args.output / 'target_weights.parquet', index=False)
    chart(daily, args.output / 'comparison.png')
    input_paths = [args.stocks / 'manifest.json', args.archive / 'manifest.json', args.events, legacy_path,
                   args.archive / 'replication/official_regular_review_membership_checked.parquet',
                   args.archive / 'replication/official_regular_review_coverage.csv',
                   args.audit_scripts / 'check_historical_inputs.py', args.audit_scripts / 'replicate_index_nav.py']
    for identifier in temporary['notice_id']:
        input_paths.extend(args.events.parent / 'csi1000_events' / f'{identifier}.{suffix}' for suffix in ('json', 'xlsx'))
    manifest = {'first_close': dates[0], 'last_session': dates[-1], 'capital_source': capital_source,
                'known_regular_reviews': len(reviewed), 'regular_review_catalog_size': len(coverage),
                'inputs_sha256': {str(path): digest(path) for path in input_paths},
                'snapshot_release_times_verified': False}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(metrics.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
