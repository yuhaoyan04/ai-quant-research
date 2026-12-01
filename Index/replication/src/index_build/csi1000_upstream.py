"""Compare CSI 1000 selection stages with frozen local benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.cli import summarize
from index_build.csi1000 import (CODE, basket, carry_review_weights, compare_daily, official_inputs, plot, resolve)
from index_build.replication import RULES, attach_capital, calculate, eligible, review_dates, review_universe, select
from index_build.sources import capital_archive, digest, load_market


CSI300, CSI500 = '000300', '000905'
MODELS = ('warm_rules', 'published_300', 'published_800_short', 'published_800', 'published_800_prior')


def csi500_events(path, calendar, ticker_map):
    symbols = {symbol[-6:]: symbol for symbol in ticker_map.index}
    if len(symbols) != len(ticker_map):
        raise ValueError('Ambiguous stock codes for CSI 500 announcements')
    rows = pd.read_csv(path, dtype={'stock_code': str}, parse_dates=['effective_date', 'announcement_date'])
    events, summaries = {}, []
    for effective, group in rows.groupby('effective_date'):
        if group['announcement_date'].nunique() != 1 or group['announcement_date'].iat[0] >= effective:
            raise ValueError(f'Adjustment was unavailable before {effective.date()}')
        if effective >= calendar[0] and effective not in calendar:
            raise ValueError(f'Invalid review session {effective.date()}')
        if len(group) != 100 or group['stock_code'].nunique() != 100 or group['action'].value_counts().to_dict() != {'add': 50, 'remove': 50}:
            raise ValueError(f'Invalid CSI 500 events for {effective.date()}')
        ids = group['stock_code'].map(symbols).map(ticker_map)
        if effective >= pd.Timestamp('2023-01-01') and ids.isna().any():
            raise ValueError(f'Unresolved recent CSI 500 identity at {effective.date()}')
        events[effective] = tuple(pd.Index(ids[group['action'].eq(action)].dropna()) for action in ('remove', 'add'))
        summaries.append({'effective_date': effective, 'resolved_membership_actions': ids.notna().sum(),
                          'official_membership_actions': len(group), 'attachment': group['source_file'].iat[0]})
    return events, pd.DataFrame(summaries)


def apply_changes(state, events):
    known_in, known_out = state
    removed, added = events
    return known_in.difference(removed).union(added), known_out.difference(added).union(removed)


def impose_csi500(ranking, modeled, known_in, known_out):
    # Apply audited changes first, then fill open seats from the model.
    target = RULES[CSI500].count
    if len(known_in) > target or not known_in.intersection(known_out).empty:
        raise ValueError('Contradictory CSI 500 membership constraints')
    rest = modeled.append(ranking.index.difference(modeled, sort=False)).difference(known_out.union(known_in), sort=False)
    if len(known_in) + len(rest) < target:
        raise ValueError('Insufficient open seats for CSI 500 reconstruction')
    return known_in.append(rest[:target - len(known_in)])


def make_research_baskets(market, sessions, start, end, snapshots, known, coverage, ticker_map, upstream300, events):
    years_start = pd.Timestamp('2019-01-02')
    first_trade = market.loc[market['observed_trade']].groupby('security_id')['trade_date'].min()
    days = market.set_index('trade_date', drop=False)
    previous = {model: {code: pd.Index([]) for code in (CSI300, CSI500, CODE)} for model in MODELS}
    empty = (pd.Index([]), pd.Index([]))
    long_state, short_state = empty, empty
    event_days = iter(sorted(events))
    next_event = next(event_days, None)
    holdings, decisions, event_audit = [], [], []

    for cutoff, prior, effective in review_dates(sessions, years_start, end):
        annual = review_universe(market, first_trade, cutoff, prior, 12)
        prices = days.loc[prior].set_index('security_id')
        investable = prices[['mark', 'circulating_shares']].gt(0).all(axis=1)
        pools = {}
        for code in (CSI300, CSI500, CODE):
            pool = eligible(annual, code, cutoff)
            pools[code] = pool.loc[pool.index.intersection(investable[investable].index)]

        published_300 = upstream300.get(effective)
        if effective >= start and published_300 is None:
            raise ValueError(f'No verified CSI 300 membership at {effective.date()}')
        while next_event is not None and next_event <= effective:
            long_state = apply_changes(long_state, events[next_event])
            if next_event.year >= 2023:
                short_state = apply_changes(short_state, events[next_event])
            next_event = next(event_days, None)
        active = prices.index[prices['mark'].gt(0)]
        long_in, long_out = long_state[0].intersection(active), long_state[1]
        short_in, short_out = short_state[0].intersection(active), short_state[1]
        event_audit.append({'effective_date': effective, 'known_csi500_in': len(long_in), 'known_csi500_out': len(long_out),
                            'short_history_csi500_in': len(short_in), 'short_history_csi500_out': len(short_out)})

        measured = effective >= pd.Timestamp('2023-01-01')
        if measured:
            observed = resolve(known.loc[known['effective_date'].eq(effective), 'instrument_id'], ticker_map)
            row = coverage.loc[effective]
            old_snapshot = snapshots.loc[snapshots['weight_as_of'].eq(row['prior_snapshot_date'])]
            old = resolve(old_snapshot['instrument_id'], ticker_map)
            if len(observed) != 1000 or len(old) != 1000 or row['announcement_date'] > prior:
                raise ValueError(f'Missing or late benchmark at {effective.date()}')

        selections, exclusions = {}, {}
        for model, incumbents in previous.items():
            base300 = select(pools[CSI300], RULES[CSI300], incumbents[CSI300]).index
            current300 = published_300 if model != 'warm_rules' and published_300 is not None else base300
            candidates500 = pools[CSI500].drop(index=current300.union(pools[CSI500].index[:300]), errors='ignore')
            current500 = select(candidates500, RULES[CSI500], incumbents[CSI500]).index
            if model == 'published_800_short' and len(short_in):
                current500 = impose_csi500(candidates500, current500, short_in.difference(current300), short_out)
            if model in ('published_800', 'published_800_prior') and len(long_in):
                current500 = impose_csi500(candidates500, current500, long_in.difference(current300), long_out)
            candidates = pools[CODE].drop(index=current300.union(current500).union(pools[CODE].index[:300]), errors='ignore')
            old_for_buffer = old if measured and model == 'published_800_prior' else incumbents[CODE]
            selected = select(candidates, RULES[CODE], old_for_buffer).index
            previous[model] = {CSI300: current300, CSI500: current500, CODE: selected}
            if measured:
                selections[model] = selected
                exclusions[model] = (current300, current500)
                book = basket(selected, prices, effective, prior, model, model)
                holdings.append(book)
                if model == 'published_800_prior':
                    carried = carry_review_weights(book.assign(index_code='published_800_carried'), old_snapshot, old, market, prices)
                    holdings.append(carried)

        if measured:
            relevant = observed.union(old)
            for selected in selections.values():
                relevant = relevant.union(selected)
            detail = pd.DataFrame({'official': relevant.isin(observed), 'official_prior': relevant.isin(old)}, index=relevant)
            detail.insert(0, 'effective_date', effective)
            detail['eligible_pool'] = detail.index.isin(pools[CODE].index)
            detail['top300_market_cap'] = detail.index.isin(pools[CODE].index[:300])
            detail['avg_size'] = annual['avg_size'].reindex(relevant)
            detail['avg_amount'] = annual['avg_amount'].reindex(relevant)
            for model, chosen in selections.items():
                detail[model] = relevant.isin(chosen)
                for code, excluded in zip((CSI300, CSI500), exclusions[model], strict=True):
                    detail[f'{model}_excluded_{code}'] = relevant.isin(excluded)
            decisions.append(detail.rename_axis('security_id').reset_index())
            print(effective.date(), {model: len(basket.intersection(observed)) for model, basket in selections.items()}, flush=True)

    return pd.concat(holdings, ignore_index=True), pd.concat(decisions, ignore_index=True), pd.DataFrame(event_audit), long_in, long_out


def load_csi300(archive, ticker_map, coverage):
    path = archive / 'replication/official_regular_review_membership_checked.parquet'
    membership = pd.read_parquet(path, filters=[('index_code', '=', CSI300)])
    date = pd.to_datetime(membership['effective_date'])
    membership = membership.loc[date.ge(pd.Timestamp('2019-01-01'))].assign(effective_date=date)
    source = coverage.loc[coverage['index_code'].eq(CSI300)].set_index('effective_date')
    result = {}
    for effective, rows in membership.groupby('effective_date'):
        if len(rows) != 300 or not source.loc[effective, 'announcement_date'] < effective:
            raise ValueError(f'Invalid CSI 300 review snapshot on {effective.date()}')
        result[effective] = resolve(rows['instrument_id'], ticker_map)
    return result


def review_summary(decisions):
    rows = []
    for date, frame in decisions.groupby('effective_date'):
        for model in MODELS:
            actual = frame.loc[frame['official']]
            missed = actual.loc[~actual[model]]
            row = {'effective_date': date, 'variant': model, 'overlap': actual[model].sum()}
            remaining = missed.copy()
            for label, flag in (('outside_eligible_pool', ~remaining['eligible_pool']),
                                ('top300_market_cap', remaining['top300_market_cap']),
                                ('excluded_by_csi300', remaining[f'{model}_excluded_{CSI300}']),
                                ('excluded_by_csi500', remaining[f'{model}_excluded_{CSI500}'])):
                row[label] = remaining.index.isin(flag.index[flag]).sum()
                remaining = remaining.loc[~remaining.index.isin(flag.index[flag])]
            row['liquidity_ranking_or_buffer'] = len(remaining)
            rows.append(row)
    return pd.DataFrame(rows)


def performance(daily):
    data = daily.rename(columns={'variant': 'index_code'})
    split = pd.Timestamp('2025-12-15')
    segments = {'full': data, '2025_dec_and_later': data.loc[data['trade_date'].ge(split)]}
    result = []
    for label, segment in segments.items():
        segment = segment.copy()
        for basis in ('price', 'total'):
            for prefix in ('', 'official_'):
                returns = segment[f'{prefix}{basis}_return'].fillna(0)
                segment[f'{prefix}{basis}_curve'] = (1 + returns).groupby(segment['index_code']).cumprod() - 1
            segment[f'{basis}_gap'] = segment[f'{basis}_curve'] - segment[f'official_{basis}_curve']
        result.append(summarize(segment).rename(columns={'index_code': 'variant'}).assign(period=label))
    return pd.concat(result, ignore_index=True)


def acceptance_table(new_reviews, frozen_dir, official, metrics, ticker_map, start, end):
    old = pd.read_csv(frozen_dir / 'review_metrics.csv', parse_dates=['effective_date'])
    columns = {'v1_overlap': 'v1', 'rules_overlap': 'rules', 'prior_membership_overlap': 'prior_membership'}
    old = old[['effective_date', *columns]].rename(columns=columns).melt('effective_date', var_name='variant', value_name='overlap')
    archive_models = ['review_membership', 'review_carried', 'monthly_replay', 'monthly_carried']
    archive_books = pd.read_parquet(frozen_dir / 'baskets.parquet', columns=['effective_date', 'security_id', 'index_code'],
                                   filters=[('index_code', 'in', archive_models)]).rename(columns={'index_code': 'variant'})
    reference = official.loc[official['effective_date'].between(start, end), ['effective_date', 'instrument_id']].copy()
    reference['security_id'] = reference['instrument_id'].map(ticker_map)
    if reference['security_id'].isna().any() or not reference.groupby('effective_date')['security_id'].nunique().eq(1000).all():
        raise ValueError('Incomplete membership reference for acceptance')
    overlaps = archive_books.merge(reference[['effective_date', 'security_id']], on=['effective_date', 'security_id'],
                                   how='inner', validate='many_to_one').groupby(['effective_date', 'variant']).size()
    carried = new_reviews.loc[new_reviews['variant'].eq('published_800_prior')].assign(variant='published_800_carried')
    all_reviews = pd.concat([old, new_reviews, carried, overlaps.reset_index(name='overlap')], ignore_index=True)
    readings = []
    for period, period_metrics in metrics.groupby('period', sort=False):
        threshold_start = start if period == 'full' else pd.Timestamp('2025-12-15')
        sample = all_reviews.loc[all_reviews['effective_date'].between(threshold_start, end)]
        shares = sample.groupby('variant').agg(reviews=('overlap', 'size'), mean_overlap=('overlap', 'mean'),
                                               minimum_overlap=('overlap', 'min'))
        expected = reference.loc[reference['effective_date'].ge(threshold_start), 'effective_date'].nunique()
        te = period_metrics.pivot(index='variant', columns='basis', values='annual_tracking_error').add_suffix('_tracking_error')
        table = te.join(shares, validate='one_to_one')
        table['membership_pass'] = table['reviews'].eq(expected) & table['mean_overlap'].ge(950)
        table['tracking_pass'] = table[['price_tracking_error', 'total_tracking_error']].le(.01).all(axis=1)
        table['pass'] = table['membership_pass'] & table['tracking_pass']
        readings.append(table.reset_index().assign(period=period))
    return pd.concat(readings, ignore_index=True)


def review_weight_diagnostics(baseline, snapshots, coverage, paths):
    date = pd.Timestamp('2026-06-15')
    comparison = baseline / 'weight_comparison.parquet'
    detail = pd.read_parquet(comparison, filters=[('trade_date', '=', date),
                             ('variant', 'in', ['review_membership', 'review_carried'])])
    prior = snapshots.loc[snapshots['weight_as_of'].eq(coverage.loc[date, 'prior_snapshot_date']), 'instrument_id']
    if len(prior) != 1000 or not detail.groupby('variant')['official_weight'].count().eq(1000).all() or detail.empty:
        raise ValueError('Incomplete review-close forensic inputs')
    detail['membership'] = np.where(detail['instrument_id'].isin(prior), 'continuing', 'entrant')
    detail['weight_difference'] = detail['replica_weight'] - detail['official_weight']
    summary = detail.groupby(['variant', 'membership'], as_index=False).agg(
        stocks=('official_weight', 'count'), official_weight=('official_weight', 'sum'),
        estimated_weight=('replica_weight', 'sum'), absolute_weight_difference=('absolute_difference', 'sum'),
        largest_weight_difference=('absolute_difference', 'max'),
    )
    paths['review_weights_sha256'] = digest(comparison)
    return detail, summary


def historical_coverage(archive, snapshots, coverage, paths):
    path = archive / 'replication/daily_nav.csv'
    archive_nav = pd.read_csv(path, dtype={'index_code': str}).query('index_code == @CODE')
    returns = archive_nav.loc[archive_nav['official_total_return'].notna()]
    active = (returns['replicated_return'] - returns['official_total_return']).dropna()
    first = snapshots['weight_as_of'].min()
    if archive_nav['trade_date'].min() != str(first.date()):
        raise ValueError('Historical replay and snapshot coverage start on different dates')
    official_replay = coverage['membership_replay_matches_observed_snapshot'].eq(True)
    paths['archived_nav_sha256'] = digest(path)
    counts = {'first_close_anchor': str(first.date()), 'last_date': str(returns['trade_date'].max()),
              'regular_reviews': len(coverage), 'verified_membership_reviews': int(official_replay.sum()),
              'regular_review_missing_appendix': int(coverage['appendix_filename'].isna().sum()),
              'complete_effective_close_weights': int(coverage['effective_date_close_weights_observed'].eq(True).sum()),
              'expected_returns': len(returns), 'replayed_total_returns': len(active),
              'unverified_returns': int(returns['replicated_return'].isna().sum()),
              'archived_total_tracking_error': active.std() * np.sqrt(252)}
    return pd.DataFrame([counts]), returns.loc[returns['replicated_return'].isna(), ['trade_date', 'status']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_code_changes_v1'))
    parser.add_argument('--archive', type=Path, default=Path('../enhancement/data/inception/20261125'))
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--baseline', type=Path, default=Path('reports/csi1000_v3'))
    parser.add_argument('--events', type=Path, default=Path('data/benchmark_v1/csi500_published_changes_20151214_20260615.csv'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not (args.cache / 'gbbq.zip').is_file():
        parser.error('choose a new output directory and provide a local capital archive')

    frozen_path = args.baseline / 'daily.csv'
    frozen = pd.read_csv(frozen_path, parse_dates=['trade_date'])
    baseline = frozen.loc[frozen['variant'].eq('v1')].rename(columns={'variant': 'index_code'})
    anchor, start, end = baseline['trade_date'].iloc[[0, 1, -1]]
    snapshots, known, coverage, archive_hashes = official_inputs(args.archive)
    all_coverage = pd.read_csv(args.archive / 'replication/official_regular_review_coverage.csv', dtype={'index_code': str},
                               parse_dates=['effective_date', 'announcement_date'])
    market, stock_hash = load_market(args.stocks, 2017, end)
    market = market.loc[market['exchange'].isin(['sh', 'sz'])]
    ticker_map = market[['instrument_id', 'security_id']].drop_duplicates().set_index('instrument_id', verify_integrity=True)['security_id']
    records, capital_source = capital_archive(args.cache)
    market = attach_capital(market, records)
    estimated_float = market['float_shares_est'].where(market['float_shares_est'].gt(0))
    estimated_float = estimated_float.groupby(market['security_id'], sort=False).ffill()
    market['circulating_shares'] = market['circulating_shares'].fillna(estimated_float)
    market['size'] = market['size'].fillna(market['mark'] * market['circulating_shares'])
    market['prior_mark'] = market.groupby('security_id', sort=False)['mark'].shift()
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    official300 = load_csi300(args.archive, ticker_map, all_coverage)
    events, event_coverage = csi500_events(args.events, sessions, ticker_map)

    books, decisions, event_audit, known_in, known_out = make_research_baskets(
        market, sessions, start, end, snapshots, known, coverage, ticker_map, official300, events,
    )
    # Use October's complete CSI 500 list exclusively as a final consistency check.
    check_path = args.cache / 'official_weights_20261030.csv'
    check = pd.read_csv(check_path, dtype={'index_code': str}).query('index_code == @CSI500')
    if len(check) != 500 or check['trade_date'].nunique() != 1 or check['trade_date'].iat[0] <= str(max(events).date()):
        raise ValueError('Invalid CSI 500 post-review audit snapshot')
    anchor500 = resolve(check['instrument_id'], ticker_map)
    post_checks = pd.DataFrame([
        {'state': 'known_in', 'inferred': len(known_in), 'disagrees': len(known_in.difference(anchor500))},
        {'state': 'known_out', 'inferred': len(known_out), 'disagrees': len(known_out.intersection(anchor500))},
    ]).assign(snapshot_date=check['trade_date'].iat[0])
    forensic, forensic_summary = review_weight_diagnostics(args.baseline, snapshots, coverage, archive_hashes)
    history, history_gaps = historical_coverage(args.archive, snapshots, coverage, archive_hashes)

    valued, _ = calculate(market, books, sessions, anchor, end)
    new_daily = compare_daily(valued, baseline).query('variant != "v1"')
    daily = pd.concat([frozen, new_daily], ignore_index=True)
    metrics = performance(daily)
    overlap = review_summary(decisions)
    acceptance = acceptance_table(overlap, args.baseline, known, metrics, ticker_map, start, end)
    args.output.mkdir(parents=True)
    for frame, name in ((metrics, 'metrics'), (overlap, 'review_metrics'), (acceptance, 'acceptance'), (daily, 'daily'),
                        (event_audit, 'csi500_event_coverage'), (event_coverage, 'csi500_attachment_coverage'),
                        (post_checks, 'csi500_october_check'),
                        (forensic_summary, 'june_review_weight_metrics'), (history, 'history_coverage'),
                        (history_gaps, 'history_gaps')):
        frame.to_csv(args.output / f'{name}.csv', index=False)
    books.to_parquet(args.output / 'baskets.parquet', index=False)
    decisions.to_parquet(args.output / 'review_decisions.parquet', index=False)
    forensic.to_parquet(args.output / 'june_review_weight_details.parquet', index=False)
    groups = ['v1', 'warm_rules', 'published_800_prior', 'published_800_carried', 'monthly_carried']
    plot(daily.loc[daily['variant'].isin(groups)], args.output / 'comparison.png')
    manifest = {'stocks_sha256': stock_hash, 'archive_sha256': archive_hashes, 'csi500_notices_sha256': digest(args.events),
                'capital': capital_source, 'frozen_returns_sha256': digest(frozen_path), 'csi500_ex_post_sha256': digest(check_path)}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
