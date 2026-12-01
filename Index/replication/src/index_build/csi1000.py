"""Evaluate CSI 1000 rule reconstruction and historical basket replay."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from index_build.cli import summarize
from index_build.replication import (
    RULES, attach_capital, banded_shares, calculate, daily_valuation, eligible, review_dates, review_universe, select,
)
from index_build.sources import capital_archive, digest, load_market


CODE = '000852'
VARIANTS = ('rules', 'prior_membership', 'review_membership', 'review_carried', 'monthly_replay', 'monthly_carried')


def official_inputs(root):
    files = {
        'snapshots': root / 'complete_weight_snapshots.parquet',
        'reviews': root / 'replication/official_regular_review_membership_checked.parquet',
        'coverage': root / 'replication/official_regular_review_coverage.csv',
    }
    snapshots = pd.read_parquet(files['snapshots'], filters=[('index_code', '=', CODE)])
    snapshots['weight_as_of'] = pd.to_datetime(snapshots['weight_as_of'])
    snapshots = snapshots.rename(columns={'normalized_benchmark_weight': 'official_weight'})
    reviews = pd.read_parquet(files['reviews'], filters=[('index_code', '=', CODE)])
    reviews['effective_date'] = pd.to_datetime(reviews['effective_date'])
    coverage = pd.read_csv(files['coverage'], dtype={'index_code': str}, parse_dates=[
        'effective_date', 'prior_snapshot_date', 'announcement_date', 'post_effective_snapshot_date',
    ])
    coverage = coverage.loc[coverage['index_code'].eq(CODE)].set_index('effective_date', verify_integrity=True)
    return snapshots, reviews, coverage, {name: digest(path) for name, path in files.items()}


def resolve(symbols, ticker_map):
    resolved = ticker_map.reindex(symbols)
    if resolved.isna().any() or resolved.duplicated().any():
        raise ValueError(f'Cannot resolve {resolved[resolved.isna() | resolved.duplicated()].index.tolist()}')
    return pd.Index(resolved, name='security_id')


def basket(ids, prices, effective, reference, variant, source, *, weights=None):
    rows = prices.reindex(ids)
    if not rows['mark'].gt(0).all():
        raise ValueError(f'{variant} {reference.date()}: no starting valuation for {rows.index[~rows["mark"].gt(0)].tolist()}')
    share_source = pd.Series('archived close weight ÷ price', index=ids)
    if weights is None:
        shares = banded_shares(rows['circulating_shares'], rows['total_shares'])
        share_source = share_source.mask(shares.notna(), 'banded circulating shares')
        share_source = share_source.mask(shares.isna(), 'circulating shares without band (total unavailable)')
        shares = pd.Series(shares, index=ids).fillna(rows['circulating_shares'])
        values = shares * rows['mark']
        if not values.gt(0).all():
            raise ValueError(f'{variant} {reference.date()}: no capital proxy for {rows.index[~values.gt(0)].tolist()}')
        weights = values / values.sum()
    if len(ids) != RULES[CODE].count or not weights.gt(0).all() or not np.isclose(weights.sum(), 1):
        raise ValueError(f'{variant} {effective.date()}: invalid basket')
    return pd.DataFrame({
        'index_code': variant, 'effective_date': effective, 'weight_reference_date': reference,
        'instrument_id': rows['instrument_id'], 'start_weight': weights,
        'start_shares': weights / rows['mark'], 'basket_source': source, 'share_source': share_source,
    }).reset_index()


def carry_review_weights(proxy, old_snapshot, old_ids, market, prior_prices):
    """Preserve observed share ratios and scale newcomers' proxy shares to that book."""
    reference = old_snapshot['weight_as_of'].iat[0]
    prior = proxy['weight_reference_date'].iat[0]
    if reference > prior:
        raise ValueError('Cannot carry a post-review weight snapshot into a review')
    proxy = proxy.set_index('security_id')
    old_prices = market.loc[market['trade_date'].eq(reference)].set_index('security_id')['mark']
    relative_shares = pd.Series(old_snapshot['official_weight'].to_numpy(), index=old_ids) / old_prices.reindex(old_ids)
    continuing = proxy.index.intersection(relative_shares.dropna().index)
    recent = market.loc[market['trade_date'].gt(reference) & market['trade_date'].le(prior)
                        & market['security_id'].isin(continuing)]
    if not recent.empty:
        _, _, _, multiplier, _, _, _ = daily_valuation(recent, recent['prior_mark'])
        splits = pd.Series(multiplier, index=recent['security_id']).groupby(level=0).prod()
        relative_shares = relative_shares * splits.reindex(old_ids, fill_value=1.)
    observed = relative_shares.reindex(continuing)
    scale = (observed / proxy['start_shares'].loc[continuing]).median()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'No common priced holdings to scale proxy shares at {prior.date()}')
    shares = observed.reindex(proxy.index).fillna(proxy['start_shares'] * scale)
    values = shares * prior_prices['mark'].reindex(proxy.index)
    proxy['start_weight'] = values / values.sum()
    proxy['start_shares'] = shares / values.sum()
    proxy['share_source'] = proxy['share_source'].mask(proxy.index.isin(continuing), 'pre-review archived weight and verified splits')
    proxy['formation_snapshot_date'] = reference
    return proxy.reset_index()


def review_baskets(market, sessions, start, end, snapshots, known_reviews, coverage, ticker_map):
    first_trade = market.loc[market['observed_trade']].groupby('security_id')['trade_date'].min()
    days = market.set_index('trade_date', drop=False)
    previous = {code: pd.Index([]) for code in ('000300', '000905', CODE)}
    holdings, decisions = [], []
    for cutoff, prior, effective in review_dates(sessions, start, end):
        prices = days.loc[prior].set_index('security_id')
        annual = review_universe(market, first_trade, cutoff, prior, 12)
        ranked = {}
        for code in previous:
            candidate = eligible(annual, code, cutoff)
            candidate = candidate.loc[prices.reindex(candidate.index)[['mark', 'circulating_shares']].gt(0).all(axis=1)]
            largest = candidate.index[:300]
            if code == '000905':
                candidate = candidate.drop(index=ranked['000300'].union(largest), errors='ignore')
            if code == CODE:
                excluded = ranked['000300'].union(ranked['000905']).union(largest)
                eligible_pool = candidate
                candidate = eligible_pool.drop(index=excluded, errors='ignore')
            ranked[code] = select(candidate, RULES[code], previous[code]).index
        expected_symbols = known_reviews.loc[known_reviews['effective_date'].eq(effective), 'instrument_id']
        review = coverage.loc[effective] if effective in coverage.index else None
        old_snapshot = snapshots.iloc[:0]
        if review is not None:
            old_snapshot = snapshots.loc[snapshots['weight_as_of'].eq(review['prior_snapshot_date'])]
        if effective >= start and (len(expected_symbols) != 1000 or len(old_snapshot) != 1000
                                   or not review['announcement_date'] <= prior):
            raise ValueError(f'{effective.date()}: missing cross-checked regular review or old basket')
        independent = ranked[CODE]
        old = resolve(old_snapshot['instrument_id'], ticker_map) if len(old_snapshot) else previous[CODE]
        seeded = select(candidate, RULES[CODE], old).index
        observed = resolve(expected_symbols, ticker_map) if len(expected_symbols) else seeded
        assignments = {
            'rules': (independent, 'public rules and local inputs'),
            'prior_membership': (seeded, 'rules with archived pre-review constituents' if len(old_snapshot) else 'rules warm-up'),
            'review_membership': (observed, 'cross-checked regular-review constituents' if len(expected_symbols) else 'rules warm-up'),
        }
        for variant, (ids, source) in assignments.items():
            holdings.append(basket(ids, prices, effective, prior, variant, source))
        review_proxy = holdings[-1].assign(index_code='review_carried')
        if len(old_snapshot):
            review_proxy = carry_review_weights(review_proxy, old_snapshot, old, market, prices)
        holdings.append(review_proxy)
        if len(expected_symbols):
            trace = pd.DataFrame({'official': annual.index.isin(observed),
                                  'rules': annual.index.isin(independent), 'prior_membership': annual.index.isin(seeded)}, index=annual.index)
            trace = trace.reindex(annual.index.union(observed, sort=False), fill_value=False)
            trace['official'] = trace.index.isin(observed)
            trace = trace.loc[trace.any(axis=1)].copy()
            trace['instrument_id'] = prices['instrument_id'].reindex(trace.index)
            trace['eligible_pool'] = trace.index.isin(eligible_pool.index)
            trace['excluded_large_cap'] = trace.index.isin(largest)
            trace['excluded_local_csi800'] = trace.index.isin(ranked['000300'].union(ranked['000905']))
            trace['candidate_after_exclusions'] = trace.index.isin(candidate.index)
            trace['avg_total_cap_proxy'] = annual['avg_size'].reindex(trace.index)
            trace['avg_amount'] = annual['avg_amount'].reindex(trace.index)
            trace.insert(0, 'effective_date', effective)
            decisions.append(trace.reset_index())
        previous = ranked
        print(f'{effective.date()} review: rules {len(independent.intersection(observed))}, '
              f'prior constituents {len(seeded.intersection(observed))} matches', flush=True)
    return pd.concat(holdings, ignore_index=True), pd.concat(decisions, ignore_index=True)


def monthly_baskets(market, sessions, start, end, snapshots, reviews, ticker_map,
                    *, review_variant='review_membership', variant='monthly_replay'):
    # Use the latest confirmed basket at review dates between the independent monthly observations.
    carried = reviews.loc[reviews['index_code'].eq(review_variant)].assign(index_code=variant)
    month_ends = sessions.to_series().groupby(sessions.to_period('M')).last().iloc[:-1]
    frames = [carried]
    for reference, frame in snapshots.loc[snapshots['weight_as_of'].isin(month_ends)
                                          & snapshots['weight_as_of'].ge(start - pd.DateOffset(months=1))].groupby('weight_as_of'):
        effective = sessions[sessions.get_loc(reference) + 1]
        if effective > end:
            continue
        prices = market.loc[market['trade_date'].eq(reference)].set_index('security_id')
        ids = resolve(frame['instrument_id'], ticker_map)
        weights = pd.Series(frame['official_weight'].to_numpy(), index=ids)
        frames.append(basket(ids, prices, effective, reference, variant,
                             'archived month-end close: ' + frame['source'].iat[0], weights=weights))
    combined = pd.concat(frames, ignore_index=True)
    # A verified regular review takes effect even if a prior-close observation falls on the same date.
    regular_dates = set(carried['effective_date'])
    return combined.loc[~combined['effective_date'].isin(regular_dates) | combined['basket_source'].isin(carried['basket_source'])]


def compare_daily(replicated, baseline):
    output = [baseline.rename(columns={'index_code': 'variant'}).assign(variant='v1')]
    official = baseline.set_index('trade_date').filter(regex=r'^official_')
    for variant, frame in replicated.groupby('index_code', sort=False):
        frame = frame.drop(columns='index_code').set_index('trade_date', verify_integrity=True)
        if not frame.index.equals(official.index[1:]):
            raise ValueError(f'{variant}: valuation sessions differ from the frozen baseline')
        frame = frame.reindex(official.index).join(official)
        for basis in ('price', 'total'):
            frame[f'{basis}_curve'] = (1 + frame[f'{basis}_return'].fillna(0)).cumprod() - 1
            frame[f'{basis}_gap'] = frame[f'{basis}_curve'] - frame[f'official_{basis}_curve']
        output.append(frame.assign(variant=variant).reset_index())
    return pd.concat(output, ignore_index=True)


def review_window_metrics(daily, effective_dates):
    dates = pd.DatetimeIndex(daily.loc[daily['variant'].eq('v1'), 'trade_date'])
    in_review_window = {day for date in effective_dates for day in dates[dates.searchsorted(date):][:15]}
    frame = daily.assign(window=np.where(daily['trade_date'].isin(in_review_window), 'first_15_sessions', 'other_sessions'))
    frame['active_price'] = frame['price_return'] - frame['official_price_return']
    frame['active_total'] = frame['total_return'] - frame['official_total_return']
    stats = frame.groupby(['variant', 'window'], as_index=False).agg(
        observations=('active_price', 'count'), price_tracking_error=('active_price', 'std'),
        total_tracking_error=('active_total', 'std'), average_active_price=('active_price', 'mean'),
    )
    stats[['price_tracking_error', 'total_tracking_error']] *= np.sqrt(252)
    return stats


def weight_audit(weights, reference, ticker_map):
    reference = reference.rename(columns={'weight_as_of': 'trade_date'}).copy()
    reference['security_id'] = reference['instrument_id'].map(ticker_map)
    keys = ['trade_date', 'security_id']
    if reference['security_id'].isna().any() or reference.duplicated(keys).any():
        raise ValueError('Check official weight snapshot identifiers')
    frames = []
    for variant, observed in weights.groupby('index_code', sort=False):
        detail = observed.merge(reference[[*keys, 'instrument_id', 'official_weight', 'source']],
                                on=keys, how='outer', validate='one_to_one', suffixes=('', '_reference'))
        detail['instrument_id'] = detail['instrument_id'].fillna(detail.pop('instrument_id_reference'))
        detail['variant'] = variant
        detail['common'] = detail['replica_weight'].notna() & detail['official_weight'].notna()
        detail['absolute_difference'] = (detail['replica_weight'].fillna(0) - detail['official_weight'].fillna(0)).abs()
        detail['official_weight_covered'] = detail['official_weight'].where(detail['common'], 0)
        frames.append(detail.drop(columns='index_code'))
    detail = pd.concat(frames, ignore_index=True)
    summary = detail.groupby(['variant', 'trade_date'], as_index=False).agg(
        overlap=('common', 'sum'), official_count=('official_weight', 'count'),
        official_weight_covered=('official_weight_covered', 'sum'), active_share=('absolute_difference', 'sum'),
        source=('source', 'first'),
    )
    summary['active_share'] /= 2
    return detail, summary


def plot(daily, output):
    figure = Figure(figsize=(11, 6), layout='constrained')
    FigureCanvasAgg(figure)
    curve, gap = figure.subplots(2, 1, sharex=True)
    reference = daily.loc[daily['variant'].eq('v1')]
    curve.plot(reference['trade_date'], reference['official_price_curve'] * 100, label='Official 000852',
               color='black', linewidth=1.6)
    for variant, frame in daily.groupby('variant', sort=False):
        curve.plot(frame['trade_date'], frame['price_curve'] * 100, label=variant, linewidth=1)
        gap.plot(frame['trade_date'], frame['price_gap'] * 100, label=variant, linewidth=1)
    curve.set_ylabel('Cumulative price return (%)')
    gap.set_ylabel('Difference (pp)')
    for axis in (curve, gap):
        axis.grid(alpha=.2)
    curve.legend(ncol=3, frameon=False)
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_code_changes_v1'))
    parser.add_argument('--archive', type=Path, default=Path('../enhancement/data/inception/20261125'))
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--baseline', type=Path, default=Path('reports/replication_v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error('choose a new output directory')
    if not (args.cache / 'gbbq.zip').is_file():
        parser.error('local capital archive is required')

    frozen_daily = args.baseline / 'daily.csv'
    frozen_reviews = args.baseline / 'reviews.csv'
    baseline = pd.read_csv(frozen_daily, dtype={'index_code': str}, parse_dates=['trade_date'])
    baseline = baseline.loc[baseline['index_code'].eq(CODE)].reset_index(drop=True)
    anchor, start, end = baseline['trade_date'].iloc[[0, 1, -1]]
    market, stock_hash = load_market(args.stocks, start.year - 2, end)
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
    snapshots, known_reviews, coverage, source_hashes = official_inputs(args.archive)

    reviews, decisions = review_baskets(market, sessions, start, end, snapshots, known_reviews, coverage, ticker_map)
    monthly = monthly_baskets(market, sessions, start, end, snapshots, reviews, ticker_map)
    monthly_carried = monthly_baskets(market, sessions, start, end, snapshots, reviews, ticker_map,
                                      review_variant='review_carried', variant='monthly_carried')
    reviews = pd.concat([reviews, monthly, monthly_carried], ignore_index=True)
    reviews = reviews.sort_values(['effective_date', 'index_code', 'security_id'], ignore_index=True)
    reference = snapshots.loc[snapshots['weight_as_of'].between(start, end)]
    replicated, weights = calculate(market, reviews, sessions, anchor, end, audit_dates=reference['weight_as_of'].unique())
    daily = compare_daily(replicated, baseline)
    summary = summarize(daily.rename(columns={'variant': 'index_code'})).rename(columns={'index_code': 'variant'})
    baseline_baskets = pd.read_csv(frozen_reviews, dtype={'index_code': str}, parse_dates=['effective_date'])
    old = baseline_baskets.loc[baseline_baskets['index_code'].eq(CODE)].groupby('effective_date')['instrument_id'].agg(set)
    actual = known_reviews.groupby('effective_date')['instrument_id'].agg(set)
    review_summary = decisions.groupby('effective_date').apply(lambda group: pd.Series({
        'v1_overlap': len(old.get(group.name, set()) & actual[group.name]),
        'rules_overlap': (group['official'] & group['rules']).sum(),
        'prior_membership_overlap': (group['official'] & group['prior_membership']).sum(),
        'official_outside_eligible_pool': (group['official'] & ~group['eligible_pool']).sum(),
        'official_excluded_as_csi800': (group['official'] & group['excluded_local_csi800']).sum(),
    }), include_groups=False).reset_index()
    detail, weight_metrics = weight_audit(weights, reference, ticker_map)
    review_windows = review_window_metrics(daily, review_summary.loc[review_summary['effective_date'].ge(start), 'effective_date'])
    manifest = {'anchor': str(anchor.date()), 'through': str(end.date()), 'official_index': CODE,
                'variants': VARIANTS, 'archive_sha256': source_hashes, 'stock_manifest_sha256': stock_hash,
                'capital': capital_source, 'frozen_daily_sha256': digest(frozen_daily),
                'frozen_reviews_sha256': digest(frozen_reviews), 'archive_release_timestamp_verified': False}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix='.csi1000-') as temporary:
        stage = Path(temporary) / 'report'
        stage.mkdir()
        for frame, name in ((daily, 'daily'), (summary, 'metrics'), (review_summary, 'review_metrics'),
                            (review_windows, 'review_window_metrics'), (weight_metrics, 'weight_metrics')):
            frame.to_csv(stage / f'{name}.csv', index=False)
        for frame, name in ((reviews, 'baskets'), (decisions, 'review_decisions'), (detail, 'weight_comparison')):
            frame.to_parquet(stage / f'{name}.parquet', index=False)
        plot(daily, stage / 'comparison.png')
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        args.output.mkdir()
        try:
            for path in sorted(stage.iterdir(), key=lambda path: path.name == 'manifest.json'):
                shutil.copyfile(path, args.output / path.name)
        except BaseException:
            shutil.rmtree(args.output)
            raise
    print(summary[['variant', 'basis', 'annual_tracking_error', 'cumulative_difference']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
