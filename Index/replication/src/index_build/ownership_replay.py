"""Compare dated shareholder identity and classification with fixed local baskets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.free_float import corrected_shares, paired_metrics, read_disclosures, read_equity
from index_build.replication import attach_capital, banded_shares, calculate
from index_build.rules_replay import BASES, NEW_BANDS, audit_membership, chart, compare, metrics
from index_build.selection_replay import audit_reference
from index_build.sources import capital_archive, digest, load_market


def verified_events(path):
    df = pd.read_csv(path, parse_dates=['report_date', 'available_date'])
    shares = df[['issued_a_shares', 'strategic_a_shares']]
    invalid = (df.isna().any().any() or not np.isfinite(shares).all().all()
               or not shares.gt(0).all().all() or not df['strategic_a_shares'].lt(df['issued_a_shares']).all()
               or df['report_date'].gt(df['available_date']).any()
               or df.duplicated(['instrument_id', 'report_date', 'available_date']).any())
    if invalid:
        raise ValueError(f'Invalid verified shareholder disclosures in {path}')
    return df


def a_share_fallback(plans, equity, date_column, raw_column, banded_column):
    """Use dated class-specific capital for uncorrected A/B or A/H securities."""
    audit = []
    for code, history in equity.items():
        target = plans.loc[plans['instrument_id'].eq(code), [date_column, raw_column, banded_column, 'effective_date']]
        if target.empty or not history['issued_a'].lt(history['TOTAL_SHARES']).any():
            continue
        history = history.copy()
        history['known_date'] = history[['effective_date', 'available_date']].max(axis=1)
        history = history.sort_values(['known_date', 'effective_date', 'available_date'])
        history = history.loc[history['effective_date'].eq(history['effective_date'].cummax())]
        keys = ['known_date', 'issued_a', 'unrestricted_a', 'TOTAL_SHARES']
        matched = pd.merge_asof(target.assign(position_row=target.index).sort_values(date_column),
                                history[keys], left_on=date_column, right_on='known_date')
        compatible = (matched['issued_a'].lt(matched['TOTAL_SHARES'])
                      & matched['unrestricted_a'].div(matched[raw_column]).between(.99, 1.01))
        matched = matched.loc[compatible].set_index('position_row')
        units, issued = matched['unrestricted_a'], matched['issued_a']
        recent = banded_shares(units, issued)
        ratio = (units / issued).round(10)
        historical = (issued * np.ceil(ratio * 10) / 10).where(ratio.gt(.10), units).where(ratio.le(.80), issued)
        revised = recent.where(matched['effective_date'].ge(NEW_BANDS), historical)
        changed = matched.loc[~np.isclose(revised, matched[banded_column])].copy()
        plans.loc[changed.index, banded_column] = revised.loc[changed.index]
        if not changed.empty:
            audit.append(changed.assign(instrument_id=code, revised_shares=revised.loc[changed.index]))
    return audit


def recompute_weights(reviews, moves, disclosures, equity, sessions, *, published_capital=False):
    keys = ['security_id', 'index_code', 'instrument_id', 'effective_date', 'weight_reference_date',
            'cutoff_date', 'raw_float_shares', 'dated_bands_shares', 'valuation_price', 'incumbent']
    positions = reviews[keys].copy()
    capital_audit = []
    if published_capital:
        capital_audit.extend(a_share_fallback(positions, equity, 'weight_reference_date',
                                            'raw_float_shares', 'dated_bands_shares'))
    plans, used = corrected_shares(positions, disclosures, 'weight_reference_date', 'effective_date',
                                   'raw_float_shares', 'dated_bands_shares', equity)
    if moves.empty:
        return plans, used, {}, moves, capital_audit
    dates = pd.Series(sessions[:-1], index=sessions[1:])
    move_columns = ['index_code', 'effective_date', 'outgoing', 'incoming', 'reference_price',
                    'terminal_price', 'source', 'raw_float', 'dated_bands']
    moves = moves[move_columns].assign(instrument_id=moves['incoming'],
                                       reference_date=moves['effective_date'].map(dates))
    if published_capital:
        capital_audit.extend(a_share_fallback(moves, equity, 'reference_date', 'raw_float', 'dated_bands'))
    revised, _ = corrected_shares(moves, disclosures, 'reference_date', 'effective_date',
                                  'raw_float', 'dated_bands', equity)
    keyed = {key: list(group.itertuples(index=False)) for key, group in revised.groupby(['index_code', 'effective_date'])}
    return plans, used, keyed, revised, capital_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('reports/rules_replay_v8/events_only'))
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_amount_verified_v1'))
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/free_float_v2'))
    parser.add_argument('--shareholders', type=Path, nargs='+', default=[
        Path('config/free_float_holders.csv'), Path('config/free_float_holder_aliases.csv')])
    parser.add_argument('--verified-events', type=Path, default=Path('config/free_float_verified_events.csv'))
    parser.add_argument('--audit-weights', type=Path, nargs='+', default=[Path('data/broad_v1/snapshots.parquet'),
                        Path('../enhancement/data/inception/20261125/complete_weight_snapshots.parquet')])
    parser.add_argument('--models', nargs='+', choices=['holder_ids', 'reported_control', 'published_capital'],
                        default=['holder_ids', 'reported_control'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')

    run = json.loads((args.baseline.parent / 'manifest.json').read_bytes())
    baseline = pd.read_csv(args.baseline / 'daily.csv', dtype={'index_code': str}, parse_dates=['trade_date'])
    reviews = pd.read_parquet(args.baseline / 'reviews.parquet')
    move_path = args.baseline / 'temporary_replacements.csv'
    moves = (pd.read_csv(move_path, dtype={'index_code': str}, parse_dates=['effective_date'])
             if move_path.is_file() else pd.DataFrame())
    fields = ['instrument_id', 'holder_group', 'name_pattern']
    mapping = pd.concat([pd.read_csv(path, usecols=fields) for path in args.shareholders], ignore_index=True)
    events = verified_events(args.verified_events)
    instruments = set(reviews['instrument_id'])
    cached = {f'{"sh" if path.stem.startswith("holders-6") else "sz"}.{path.stem[-6:]}'
              for path in args.cache.glob('holders-*.json')
              if (args.cache / ('equity-' + path.stem[-6:] + '.json')).is_file()}
    codes = cached.intersection(instruments).union(mapping['instrument_id'])
    equity = read_equity(args.cache, sorted(codes))
    end = pd.Timestamp(run['through'])
    start = pd.Timestamp(json.loads((args.stocks / 'manifest.json').read_bytes())['start_date'])
    market, stock_hash = load_market(args.stocks, start.year, end)
    capital, capital_source = capital_archive(args.capital)
    if stock_hash != run['stock_manifest_sha256'] or capital_source['sha256'] != run['capital']['sha256']:
        raise ValueError('Ownership replay requires the same stock and share archive as the baseline')
    market = attach_capital(market.loc[market['exchange'].isin(['sh', 'sz'])], capital)
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    fields = ['index_code', 'trade_date', *[f'official_{basis}_{kind}' for basis in BASES for kind in ('return', 'nav')]]
    official = baseline[fields]
    reference = audit_reference(args.audit_weights, pd.Timestamp('2026-10-30'))
    reference = reference.loc[reference['index_code'].isin(reviews['index_code'])]
    args.output.mkdir(parents=True)
    comparisons, segments, aliases = [], [], []
    baseline_model = baseline['model'].unique().item()
    for label in dict.fromkeys(args.models):
        folder = args.output / label
        folder.mkdir()
        print(f'Replaying {label} with fixed baskets from {args.baseline}', flush=True)
        evidence = read_disclosures(args.cache, mapping, equity, holder_ids=True,
                                    use_reported_control=label == 'reported_control', identity_audit=aliases)
        evidence = pd.concat([evidence, events], ignore_index=True)
        evidence = evidence.sort_values(['instrument_id', 'report_date', 'available_date'])
        plans, used, keyed, revised, capital_audit = recompute_weights(
            reviews, moves, evidence, equity, sessions, published_capital=label == 'published_capital')
        used.to_csv(folder / 'disclosure_usage.csv', index=False)
        if capital_audit:
            pd.concat(capital_audit).to_csv(folder / 'share_class_adjustments.csv', index=False)
        returns, weights = calculate(market, plans, sessions, sessions[0], end, replacements=keyed,
                                    audit_dates=reference['trade_date'].unique())
        daily = compare(returns.assign(model=label), official)
        comparisons_by_basis, cumulative = paired_metrics(baseline, daily, baseline_model=baseline_model)
        comparisons.append(comparisons_by_basis.assign(experiment=label))
        segments.append(cumulative.assign(experiment=label))
        daily.to_csv(folder / 'daily.csv', index=False)
        plans.to_parquet(folder / 'reviews.parquet', index=False)
        metrics(daily).to_csv(folder / 'metrics.csv', index=False)
        audit_membership(weights, reference).to_csv(folder / 'membership_overlap.csv', index=False)
        revised.to_csv(folder / 'temporary_replacements.csv', index=False)
        chart(daily.assign(model='dated_bands'), official, folder / 'nav_comparison.png')
        print(comparisons_by_basis.loc[comparisons_by_basis['basis'].eq('total')].to_string(index=False), flush=True)
    pd.concat(comparisons, ignore_index=True).to_csv(args.output / 'paired_tracking_error.csv', index=False)
    pd.concat(segments, ignore_index=True).to_csv(args.output / 'continuous_return_differences.csv', index=False)
    if aliases:
        pd.concat(aliases, ignore_index=True).drop_duplicates().to_csv(args.output / 'holder_identity_matches.csv', index=False)
    receipt = {'baseline': str(args.baseline), 'through': str(end.date()), 'stock_manifest_sha256': stock_hash,
               'capital': capital_source, 'models': args.models,
               'baseline_reviews_sha256': digest(args.baseline / 'reviews.parquet'),
               'baseline_daily_sha256': digest(args.baseline / 'daily.csv'),
               'baseline_moves_sha256': digest(move_path) if move_path.is_file() else None,
               'shareholders_sha256': {str(path): digest(path) for path in args.shareholders},
               'verified_events_sha256': digest(args.verified_events)}
    receipt['disclosures_sha256'] = {name: digest(args.cache / name) for code in sorted(codes)
                                     for name in (f'holders-{code[-6:]}.json', f'equity-{code[-6:]}.json')}
    (args.output / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
