"""Apply verified missing stock quotes to already constructed index holdings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.fixed_window import compare_windows, reference_constituents
from index_build.replication import attach_capital, calculate
from index_build.rules_replay import BASES, audit_membership, chart, compare, metrics
from index_build.security_audit import CODE_CHANGES, STOCKS
from index_build.sources import capital_archive, digest, load_market


VALUATION = ['trade_date', 'index_code', 'price_return', 'total_return', 'suspended_weight',
             'missing_weight', 'unclassified_action_weight']


def missing_verified_quotes(path, market, sessions, capital):
    quotes = pd.read_csv(path, parse_dates=['trade_date'])
    keys = ['instrument_id', 'trade_date']
    dates = pd.Series(sessions[1:], index=sessions[:-1])
    traded = quotes['price_audit_status'].eq('legacy_proportional_link_verified')
    suspended = quotes['price_audit_status'].eq('documented_suspension')
    if (quotes.duplicated(keys).any() or not (traded | suspended).all()
            or not np.allclose(quotes['close'] / quotes['pre_close'] - 1, quotes['qfq_return_1d'], rtol=0, atol=1e-12)):
        raise ValueError('Unverified or inconsistent stock price repair')
    quotes = quotes.assign(security_id=quotes['instrument_id'], available_date=quotes['trade_date'].map(dates),
                           observed_trade=traded, trade_status=traded.astype(int),
                           return_reference_consistent=traded, float_shares_est=np.nan, amount=np.nan)
    quotes = quotes.loc[quotes['trade_date'].isin(sessions)]
    revised = attach_capital(quotes.sort_values('trade_date'), capital)
    current = pd.MultiIndex.from_frame(market[keys])
    return revised.loc[~pd.MultiIndex.from_frame(revised[keys]).isin(current)]


def repair_bounds(review_dates, gaps, repairs):
    relevant = gaps.loc[gaps['missing_quote_or_reference'], ['trade_date', 'instrument_id']]
    applicable = relevant.merge(repairs[['trade_date', 'instrument_id']], on=['trade_date', 'instrument_id'])
    if applicable.empty:
        return None
    # Initialize from the last regular basket before the first gap. Run through the
    # next regular basket after the final gap to reset share quantities and marks.
    start = review_dates[review_dates <= applicable['trade_date'].min()].max()
    end = review_dates[review_dates > applicable['trade_date'].max()].min()
    return start, end


def update_rows(existing, revised, left, right, date='trade_date'):
    if existing.empty:
        return revised
    return pd.concat([existing.loc[~existing[date].between(left, right)], revised], ignore_index=True)


def splice_early_replay(folder, early, series):
    fields = ['index_code', 'effective_date', 'security_id', 'weight_reference_date',
              'valuation_price', 'start_shares']
    old = pd.read_parquet(folder / 'reviews.parquet', columns=fields)
    new = pd.read_parquet(early / 'reviews.parquet', columns=fields)
    through = new['effective_date'].max()
    first = new['effective_date'].min()
    ordered = fields[:3]
    pd.testing.assert_frame_equal(old.loc[old['effective_date'].le(through)].sort_values(ordered).reset_index(drop=True),
                                  new.sort_values(ordered).reset_index(drop=True))
    for name, date, existing in series:
        replacement = pd.read_csv(early / name, dtype={'index_code': str}, parse_dates=[date])
        if name == 'daily.csv':
            closes = existing.loc[existing[date].le(through), ['index_code', date]]
            pd.testing.assert_frame_equal(closes.reset_index(drop=True),
                                          replacement[['index_code', date]].reset_index(drop=True))
        yield update_rows(existing, replacement, first, through, date)


def repair_window(folder, output, quotes, stocks, capital, expected_stock_hash, reference, early=None):
    daily = pd.read_csv(folder / 'daily.csv', dtype={'index_code': str}, parse_dates=['trade_date'])
    gaps = pd.read_csv(folder / 'valuation_gaps.csv', dtype={'index_code': str}, parse_dates=['trade_date'])
    impacts = pd.read_csv(folder / 'exit_impact.csv', dtype={'index_code': str}, parse_dates=['trade_date'])
    overlaps = pd.read_csv(folder / 'membership_overlap.csv', dtype={'index_code': str}, parse_dates=['trade_date'])
    moves = pd.read_csv(folder / 'temporary_replacements.csv', dtype={'index_code': str}, parse_dates=['effective_date'])
    if early is not None and early.is_dir():
        series = [('daily.csv', 'trade_date', daily), ('valuation_gaps.csv', 'trade_date', gaps),
                  ('exit_impact.csv', 'trade_date', impacts), ('membership_overlap.csv', 'trade_date', overlaps),
                  ('temporary_replacements.csv', 'effective_date', moves)]
        daily, gaps, impacts, overlaps, moves = splice_early_replay(folder, early, series)
    official_cols = ['trade_date', 'index_code', *[
        f'official_{basis}_{value}' for basis in BASES for value in ('return', 'nav')]]
    official = daily[official_cols]
    dates = pd.read_parquet(folder / 'reviews.parquet', columns=['effective_date'])['effective_date']
    bounds = repair_bounds(dates, gaps, pd.read_csv(quotes, parse_dates=['trade_date']))
    if bounds is not None:
        first, end = bounds
        if pd.isna(end):
            end = daily['trade_date'].max()
        market, stock_hash = load_market(stocks, (first - pd.Timedelta(days=10)).year, end)
        if stock_hash != expected_stock_hash:
            raise ValueError('Stock input differs from the basket construction run')
        market = attach_capital(market.loc[market['exchange'].isin(['sh', 'sz'])], capital)
        sessions = pd.DatetimeIndex(market['trade_date'].unique())
        fixes = missing_verified_quotes(quotes, market, sessions, capital)
        plans = pd.read_parquet(folder / 'reviews.parquet')
        # Indices already active on the replay's first day have a common regular review.
        plans = plans.loc[plans['effective_date'].between(first, end)]
        within = moves.loc[moves['effective_date'].between(first, end)]
        keyed = {key: list(group.itertuples(index=False)) for key, group in within.groupby(['index_code', 'effective_date'])}
        market = pd.concat([market, fixes], ignore_index=True).sort_values(['trade_date', 'security_id'])
        gap_rows, exit_rows = [], []
        subset = reference.loc[reference['trade_date'].between(first, end)
                               & reference['index_code'].isin(plans['index_code'])]
        returns, weights = calculate(market, plans, sessions, sessions[0], end, replacements=keyed,
                                      audit_dates=subset['trade_date'].unique(), gap_audit=gap_rows, exit_audit=exit_rows)
        # Match and replace only the index-days handled by this replay.
        left = daily[VALUATION].set_index(VALUATION[:2])
        right = returns.set_index(VALUATION[:2])
        left.loc[right.index, right.columns] = right
        daily = compare(left.reset_index().assign(model=folder.name), official)
        gaps = update_rows(gaps, pd.concat(gap_rows) if gap_rows else gaps.iloc[:0], first, end)
        impacts = update_rows(impacts, pd.DataFrame(exit_rows), first, end)
        if weights is not None:
            weights = weights.assign(instrument_id=weights['security_id'])
            overlaps = update_rows(overlaps, audit_membership(weights, subset), first, end)
        fixes.to_csv(output / 'verified_stock_quotes.csv', index=False, columns=[
            'instrument_id', 'trade_date', 'close', 'pre_close', 'price_audit_status', 'evidence'])
    elif early is not None and early.is_dir():
        daily = compare(daily[VALUATION].assign(model=folder.name), official)
    daily.to_csv(output / 'daily.csv', index=False)
    metrics(daily).to_csv(output / 'metrics.csv', index=False)
    gaps.to_csv(output / 'valuation_gaps.csv', index=False)
    impacts.to_csv(output / 'exit_impact.csv', index=False)
    overlaps.to_csv(output / 'membership_overlap.csv', index=False)
    moves.to_csv(output / 'temporary_replacements.csv', index=False)
    chart(daily.assign(model='dated_bands'), official, output / 'nav_comparison.png')
    return daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run', type=Path, default=Path('reports/fixed_window_v1'))
    parser.add_argument('--early-event-run', type=Path)
    parser.add_argument('--quotes', type=Path, default=Path('reports/lifetime_v1/equity_repair_600387.csv'))
    parser.add_argument('--stocks', type=Path, default=STOCKS)
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')
    receipt = json.loads((args.from_run / 'manifest.json').read_bytes())
    capital, source = capital_archive(args.capital)
    if source['sha256'] != receipt['capital']['sha256']:
        raise ValueError('Capital input differs from the basket construction run')
    event_manifest = args.early_event_run / 'manifest.json' if args.early_event_run is not None else None
    if event_manifest is not None:
        event_source = json.loads(event_manifest.read_bytes())
        if (event_source['stock_manifest_sha256'] != receipt['stock_manifest_sha256']
                or event_source['capital']['sha256'] != source['sha256']):
            raise ValueError('Early event replay has different stock or capital inputs')
    references = [Path('data/broad_v1/snapshots.parquet'),
                  Path('../Index-Enhance/data/inception/20261125/complete_weight_snapshots.parquet')]
    reference = reference_constituents(references, pd.read_csv(CODE_CHANGES))
    args.output.mkdir(parents=True)
    models = {}
    for months in receipt['selection_months']:
        stage = f'lookback_{months:02d}'
        print(f'Rechecking valuation for {stage}', flush=True)
        folder = args.output / stage
        folder.mkdir()
        early = args.early_event_run / stage if args.early_event_run is not None else None
        models[months] = repair_window(args.from_run / stage, folder, args.quotes, args.stocks, capital,
                                       receipt['stock_manifest_sha256'], reference, early)
    compare_windows(models, args.output)
    applied = {'original_run': str(args.from_run), 'original_manifest_sha256': digest(args.from_run / 'manifest.json'),
               'verified_quotes_sha256': digest(args.quotes), 'stock_manifest_sha256': receipt['stock_manifest_sha256'],
               'earlier_event_run': str(args.early_event_run) if event_manifest is not None else None,
               'earlier_event_manifest_sha256': digest(event_manifest) if event_manifest is not None else None}
    (args.output / 'manifest.json').write_text(json.dumps(applied, indent=2) + '\n')


if __name__ == '__main__':
    main()
