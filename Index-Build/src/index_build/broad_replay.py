"""Compare archived weights and announcement-driven replay across broad CSI indices."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from index_build.broad_inputs import COUNTS, TOTAL, dated_code
from index_build.csi1000_history import audit_tools, capital_values, replay, report_outputs, required_prices, schedule
from index_build.replication import cap_weights
from index_build.sources import digest


END = '2026-11-25'
NAMES = {'000300': 'CSI 300', '000905': 'CSI 500', '000906': 'CSI 800', '930050': 'CSI A50'}
STRATEGIES = ('archive_only', 'archive_plus_reviews')
REFERENCE_CAPITAL = 'reviews_with_800_capital'


def official_daily(cache, code):
    curves = []
    for ticker, name in ((code, 'price'), (TOTAL[code], 'total_return')):
        path = cache / f'{ticker}.json'
        payload = json.loads(path.read_bytes())
        frame = pd.DataFrame(payload['data'])
        if str(payload['code']) != '200' or set(frame['indexCode']) != {ticker}:
            raise ValueError(f'Incorrect benchmark source at {path}')
        dates = pd.to_datetime(frame['tradeDate'], format='%Y%m%d').dt.strftime('%Y-%m-%d')
        value = pd.Series(frame['close'].astype(float).to_numpy(), index=dates, name=name)
        if not value.index.is_unique or not np.isfinite(value).all() or not value.gt(0).all():
            raise ValueError(f'Invalid benchmark levels in {path}')
        curves.append(value)
    result = pd.concat(curves, axis=1).sort_index()
    if result.isna().any().any():
        raise ValueError(f'Misaligned price and total return series for {code}')
    return result.pct_change(fill_method=None).add_suffix('_daily_return').reset_index(names='trade_date')


def membership_index(weights):
    by_code = {code: {day: set(frame['instrument_id']) for day, frame in subset.groupby('weight_as_of')}
               for code, subset in weights.groupby('index_code')}
    unions = {}
    checks = []
    for day in sorted(by_code['000300'].keys() & by_code['000905'].keys()):
        large, mid = by_code['000300'][day], by_code['000905'][day]
        union = large | mid
        combined = by_code['000906'].get(day)
        if len(union) == COUNTS['000906']:
            unions[day] = union
        checks.append({'trade_date': day, 'parent_union_count': len(union), 'parent_overlap': len(large & mid),
                       'direct_800_snapshot': combined is not None,
                       'direct_800_matches': len(union & combined) if combined is not None else np.nan})
    for day, basket in unions.items():
        by_code['000906'].setdefault(day, basket)
    return by_code, pd.DataFrame(checks)


def review_plan(code, dates, baskets, changes):
    reviewed, checks = {}, []
    for day, group in changes.loc[changes['effective_date'].isin(dates[1:])].groupby('effective_date'):
        before = max((date for date in baskets if date < day), default=None)
        after = min((date for date in baskets if date >= day), default=None)
        out = set(group.loc[group['action'].eq('remove'), 'instrument_id'])
        added = set(group.loc[group['action'].eq('add'), 'instrument_id'])
        row = {'index_code': code, 'effective_date': day, 'before_snapshot': before, 'after_snapshot': after,
               'out_count': len(out), 'in_count': len(added), 'expected_count': COUNTS[code],
               'source': group['source'].iloc[0], 'applied': False}
        if before is None or (pd.Timestamp(day) - pd.Timestamp(before)).days > 40:
            checks.append(row | {'status': 'no_recent_prior_membership'})
            continue
        previous = {dated_code(item, day) for item in baskets[before]}
        if (not out <= previous or added & previous or len(added) != len(out)
                or len(previous) != COUNTS[code]):
            checks.append(row | {'status': 'changes_disagree_with_prior_membership'})
            continue
        members = (previous - out) | added
        reviewed[day] = pd.Index(sorted(members))
        observed = {dated_code(item, day) for item in baskets[after]} if after else None
        checks.append(row | {'applied': True, 'status': 'applied',
                             'next_snapshot_overlap': len(members & observed) if observed is not None else np.nan})
    return reviewed, pd.DataFrame(checks)


def a50_caps(weights):
    capped = cap_weights(weights, .1)
    if capped.nlargest(5).sum() <= .40:
        return capped
    # Keep relative weights below the cap and lower the common cap until the top five sum to 40%.
    lo, hi = .40 / 5, .10
    for _ in range(42):
        cap = (lo + hi) / 2
        candidate = cap_weights(weights, cap)
        if candidate.nlargest(5).sum() <= .40:
            lo = cap
        else:
            hi = cap
    return cap_weights(weights, lo)


def a50_reference_capital(weights, stocks, updates, capital):
    large = weights.loc[weights['index_code'].eq('000906')]
    result, evidence = capital.copy(), []
    for update in updates:
        if update.source != 'regular_review':
            continue
        eligible = large.loc[large['weight_as_of'].le(update.prior)]
        reference = eligible['weight_as_of'].max()
        if not reference:
            continue
        known = eligible.loc[eligible['weight_as_of'].eq(reference)].set_index('instrument_id')['normalized_benchmark_weight']
        matching = known.index.intersection(update.members)
        date = pd.Timestamp(reference)
        prices = pd.read_parquet(stocks / 'daily' / f'year={date.year}' / 'data.parquet', columns=['instrument_id', 'close'], filters=[
            ('trade_date', '=', date.date()), ('instrument_id', 'in', matching.tolist()), ('canonical_security_day', '=', True),
        ]).set_index('instrument_id', verify_integrity=True)['close']
        implied = known.reindex(matching) / prices.where(prices.gt(0))
        prior_local = capital[update.prior].reindex(update.members)
        multiplier = (implied / prior_local.where(prior_local.gt(0))).dropna().median()
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f'Cannot align adjusted share proxies at {update.day}')
        result[update.prior] = implied.reindex(update.members).fillna(prior_local * multiplier)
        evidence.append({'effective_date': update.day, 'reference_snapshot_date': reference,
                         'constituents_with_implied_shares': implied.notna().sum(), 'constituents': len(update.members)})
    return result, pd.DataFrame(evidence)


def apply_cash_reference_overrides(cache, stocks, actions, sessions):
    path = cache / 'cash_reference_overrides.csv'
    table = pd.read_csv(path)
    if table.duplicated(['trade_date', 'instrument_id']).any():
        raise ValueError('Duplicate cash reference override')
    timing = dict(zip(sessions.iloc[1:], sessions.iloc[:-1], strict=True))
    checks, assets = [], [path]
    for row in table.itertuples(index=False):
        paper = cache / row.pdf
        if (digest(paper) != row.pdf_sha256 or row.published_date > row.prior_date
                or timing[row.trade_date] != row.prior_date):
            raise ValueError(f'Unverified cash reference event in {paper}')
        dates = pd.to_datetime([row.prior_date, row.trade_date])
        quotes = pd.read_parquet(stocks / 'daily' / f'year={dates[1].year}' / 'data.parquet',
                                 columns=['trade_date', 'close', 'pre_close'], filters=[
                                     ('instrument_id', '=', row.instrument_id), ('trade_date', 'in', dates.date.tolist()),
                                     ('canonical_security_day', '=', True),
                                 ])
        quotes['trade_date'] = quotes['trade_date'].astype(str)
        quotes = quotes.set_index('trade_date', verify_integrity=True)
        quoted_difference = quotes.loc[row.prior_date, 'close'] - quotes.loc[row.trade_date, 'pre_close']
        record = actions[row.trade_date].loc[row.instrument_id]
        if (not np.isclose(quoted_difference, row.cash_used_in_ex_reference, rtol=0, atol=.005)
                or not np.isclose(record['cash'], row.cash_per_eligible_share, rtol=0, atol=1e-6)
                or not record[['bonus', 'rights', 'rights_proceeds']].eq(0).all()):
            raise ValueError(f'Cash event does not reconcile to quote or capital archive in {paper}')
        actions[row.trade_date].loc[row.instrument_id, 'cash'] = row.cash_used_in_ex_reference
        checks.append({'instrument_id': row.instrument_id, 'trade_date': row.trade_date, 'quoted_ex_drop': quoted_difference,
                       'published_cash_per_eligible_share': row.cash_per_eligible_share,
                       'published_ex_reference_cash': row.cash_used_in_ex_reference, 'source_url': row.source_url})
        assets.append(paper)
    return pd.DataFrame(checks), assets


def observed_overlap(code, schedules, review_checks, baskets):
    rows = []
    for label, updates in schedules.items():
        times = {update.day: update.members for update in updates}
        for review in review_checks.itertuples(index=False):
            after = review.after_snapshot
            if not after or (pd.Timestamp(after) - pd.Timestamp(review.effective_date)).days > 35:
                continue
            members = times[max(day for day in times if day <= review.effective_date)]
            expected = {dated_code(item, review.effective_date) for item in baskets[after]}
            actual = {dated_code(item, review.effective_date) for item in members}
            rows.append({'index_code': code, 'variant': label, 'effective_date': review.effective_date,
                         'reference_snapshot_date': after, 'reference_count': len(expected),
                         'overlap': len(actual & expected), 'reference_same_day': review.effective_date == after})
    return pd.DataFrame(rows)


def evaluation(daily):
    common_start = daily.groupby('index_code')['trade_date'].min().max()
    rows = []
    for (code, variant), group in daily.groupby(['index_code', 'variant'], sort=False):
        for label, segment in [('available', group), ('common', group.loc[group['trade_date'].ge(common_start)])]:
            events = segment.loc[segment['trade_date'].gt(segment['trade_date'].iloc[0])
                                 & segment['price_active'].notna() & segment['total_active'].notna()]
            for basis in ('price', 'total'):
                active = events[f'{basis}_active']
                values = events[f'{basis}_return'].add(1).prod() - events[f'official_{basis}_return'].add(1).prod()
                rows.append({'index_code': code, 'variant': variant, 'window': label, 'basis': basis,
                             'anchor': segment['trade_date'].iloc[0], 'through': segment['trade_date'].iloc[-1],
                             'returns': len(events), 'tracking_error': active.std() * np.sqrt(252),
                             'mean_abs_daily_bp': active.abs().mean() * 1e4, 'cumulative_gap_pp': values * 100})
    return pd.DataFrame(rows)


def plot(daily, destination):
    fig = Figure(figsize=(12, 7), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flatten()
    for (code, group), ax in zip(daily.groupby('index_code'), axes, strict=True):
        final = group.loc[group['variant'].eq(REFERENCE_CAPITAL if code == '930050' else STRATEGIES[1])]
        dates = pd.to_datetime(final['trade_date'])
        ax.plot(dates, final['official_total_nav'], label='Official index', color='#222222', linewidth=1.35)
        ax.plot(dates, final['total_nav'], label='Replay with reviews', color='#226ca3', linewidth=1, linestyle='--')
        ax.set_title(NAMES[code], loc='left')
        ax.set_ylabel('Total return NAV')
        ax.grid(alpha=.19)
    axes[0].legend(frameon=False)
    fig.savefig(destination, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('../Index-Enhance/data/inception/20261125'))
    parser.add_argument('--audit-scripts', type=Path, default=Path('../Index-Enhance/scripts'))
    parser.add_argument('--stocks', type=Path, default=Path('../A-Share/data/processed/daily_qfq_rebuilt_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/broad_v1'))
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not (args.capital / 'gbbq.zip').exists():
        parser.error('choose a new output folder and provide the local capital archive')
    audit, accounting = audit_tools(args.audit_scripts)
    sessions = pd.read_csv(args.archive / 'calendar.csv', dtype=str)['trade_date']
    weights = pd.read_parquet(args.cache / 'snapshots.parquet')
    changes = pd.read_csv(args.cache / 'regular_changes.csv', dtype=str)
    temporary = pd.read_csv(args.cache / 'temporary_changes.csv', dtype={'index_code': str})
    memberships, union_check = membership_index(weights)
    cases, requests, checks, overlap, use_updates = {}, [], [], [], []
    for code, anchors in weights.groupby('index_code'):
        benchmark = official_daily(args.cache, code)
        anchor = anchors['weight_as_of'].min()
        expected = sessions.loc[sessions.between(anchor, END)].tolist()
        benchmark = benchmark.loc[benchmark['trade_date'].between(anchor, END)].copy()
        if benchmark['trade_date'].tolist() != expected:
            raise ValueError(f'Incomplete benchmark after initial anchor for {code}')
        benchmark.loc[benchmark['trade_date'].eq(anchor), ['price_daily_return', 'total_return_daily_return']] = np.nan
        regular, quality = review_plan(code, expected, memberships[code], changes.loc[changes['index_code'].eq(code)])
        moves = temporary.loc[temporary['index_code'].eq(code) & temporary['effective_date'].isin(expected[1:])].copy()
        latest_session = dict(zip(expected[1:], expected[:-1], strict=True))
        moves['notice_close_date'] = moves['effective_date'].map(latest_session)
        schedules = {label: schedule(expected, anchors, regular if label == STRATEGIES[1] else {}, moves) for label in STRATEGIES}
        if code == '930050':
            schedules[REFERENCE_CAPITAL] = schedules[STRATEGIES[1]]
        cases[code] = benchmark, expected, moves, schedules
        requests.append(required_prices(expected, schedules, code=code))
        use_updates.extend(schedules[STRATEGIES[1]])
        checks.append(quality)
        overlap.append(observed_overlap(code, schedules, quality, memberships[code]))
        print(f'{code}: {len(expected) - 1} sessions, {len(regular)} applied regular reviews', flush=True)

    keys = ['index_code', 'weight_as_of', 'trade_date', 'instrument_id']
    identity = pd.concat(requests, ignore_index=True).rename(columns={'instrument_id': 'book_id'})
    identity['instrument_id'] = [dated_code(symbol, date) for symbol, date in zip(identity['book_id'], identity['trade_date'], strict=True)]
    required = identity[keys].drop_duplicates()
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        audit.audit_prices(args.archive, args.stocks, folder, required.copy(), sessions)
        prices = accounting.read_price_panels(folder)
    prices = prices.merge(identity, on=keys, validate='one_to_many').drop(columns='instrument_id').rename(columns={'book_id': 'instrument_id'})
    capital, source = capital_values(args.capital, args.stocks, use_updates)
    a50_capital, weight_evidence = a50_reference_capital(weights, args.stocks, cases['930050'][3][STRATEGIES[1]], capital)
    actions = accounting.capital_events(args.capital)
    cash_checks, cash_assets = apply_cash_reference_overrides(args.cache, args.stocks, actions, sessions)
    daily_frames, target_frames = [], []
    for code, (benchmark, dates, moves, schedules) in cases.items():
        selected = prices.loc[prices['index_code'].eq(code)]
        panel = {(anchor, day): rows.set_index('instrument_id', verify_integrity=True)[accounting.RETURN_COLUMNS]
                 for (anchor, day), rows in selected.groupby(['weight_as_of', 'trade_date'], sort=False)}
        print(f'{code}: replaying both weight schedules', flush=True)
        outputs = [replay(label, dates, updates, panel, actions, a50_capital if label == REFERENCE_CAPITAL else capital, moves, accounting,
                          review_cap=a50_caps if code == '930050' else None) for label, updates in schedules.items()]
        daily, _ = report_outputs(pd.concat([result for result, _ in outputs], ignore_index=True), benchmark)
        daily_frames.append(daily.assign(index_code=code))
        target_frames.extend(holdings.assign(index_code=code) for _, holdings in outputs)
    daily = pd.concat(daily_frames, ignore_index=True)
    metrics = evaluation(daily)
    review_checks = pd.concat(checks, ignore_index=True)
    overlaps = pd.concat(overlap, ignore_index=True)
    args.output.mkdir(parents=True)
    for frame, name in ((daily, 'daily'), (metrics, 'metrics'), (review_checks, 'review_checks'), (overlaps, 'review_overlap'),
                        (union_check, 'csi800_union_checks'), (weight_evidence, 'a50_weight_reference'),
                        (cash_checks, 'cash_reference_checks')):
        frame.to_csv(args.output / f'{name}.csv', index=False)
    pd.concat(target_frames, ignore_index=True).to_parquet(args.output / 'target_weights.parquet', index=False)
    plot(daily, args.output / 'comparison.png')
    assets = [args.cache / f'{code}.json' for code in list(COUNTS) + list(TOTAL.values())]
    assets.extend(args.cache / name for name in ('snapshots.parquet', 'regular_changes.csv', 'temporary_changes.csv', 'input_hashes.json'))
    assets.extend([args.stocks / 'manifest.json', args.archive / 'calendar.csv'])
    assets.extend(cash_assets)
    receipt = {'through': END, 'capital': source, 'historical_release_times_verified': False,
               'inputs_sha256': {str(path): digest(path) for path in assets}}
    (args.output / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(metrics.loc[metrics['basis'].eq('total')].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
