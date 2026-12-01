"""Rebuild independent baskets with dated A-share capital and eligibility evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.free_float import corrected_shares, paired_metrics, read_disclosures, read_equity
from index_build.replication import attach_capital, calculate
from index_build.rules_replay import BASES, audit_membership, chart, compare, metrics, reviews_from_stocks, schedule
from index_build.sources import capital_archive, digest, load_market


HALT_RULE_START = pd.Timestamp('2023-12-11')
BASELINE_MODEL = 'shareholder_bands'


def apply_a_share_capital(market, equity):
    """Use the latest effective, publicly available A-share class for size ranking."""
    observations = []
    for code, rows in equity.items():
        if not rows['issued_a'].lt(rows['TOTAL_SHARES']).any():
            continue
        rows = rows.assign(known_date=rows[['effective_date', 'available_date']].max(axis=1))
        rows = rows.sort_values(['known_date', 'effective_date', 'available_date'])
        rows = rows.loc[rows['effective_date'].eq(rows['effective_date'].cummax())].drop_duplicates('known_date', keep='last')
        observations.append(rows[['known_date', 'issued_a']].assign(instrument_id=code))
    coverage = ['instrument_id', 'first_session', 'last_session', 'observations']
    if not observations:
        return pd.DataFrame(columns=coverage)
    history = pd.concat(observations, ignore_index=True).sort_values('known_date')
    columns = ['instrument_id', 'trade_date', 'mark', 'total_shares', 'circulating_shares']
    selected = market.loc[market['instrument_id'].isin(history['instrument_id']), columns]
    selected = selected.assign(market_row=selected.index)
    dated = pd.merge_asof(selected, history, left_on='trade_date', right_on='known_date', by='instrument_id')
    usable = (dated['issued_a'].gt(0) & dated['mark'].gt(0)
              & dated['issued_a'].ge(dated['circulating_shares'] * .99)
              & dated['issued_a'].lt(dated['total_shares'] * .999))
    changed = dated.loc[usable].set_index('market_row')
    market.loc[changed.index, 'size'] = changed['mark'] * changed['issued_a']
    return changed.groupby('instrument_id', as_index=False).agg(
        first_session=('trade_date', 'min'), last_session=('trade_date', 'max'), observations=('trade_date', 'size'))


def halt_exclusions(market, sessions, end):
    """Identify long stops using confirmed nontrading rows and known resumptions."""
    session_number = pd.Series(np.arange(len(sessions)), index=sessions)
    stopped = market.loc[market['trade_status'].eq(0) & ~market['observed_trade'],
                         ['security_id', 'trade_date', 'available_date']]
    stopped = stopped.sort_values(['security_id', 'trade_date']).copy()
    stopped['session'] = stopped['trade_date'].map(session_number)
    continued = stopped['security_id'].eq(stopped['security_id'].shift()) & stopped['session'].diff().eq(1)
    stopped['stop_run'] = (~continued).cumsum()
    runs = stopped.groupby('stop_run', as_index=False).agg(
        security_id=('security_id', 'first'), start=('session', 'first'), end=('session', 'last'),
        first_available=('available_date', 'first'))
    runs = runs.loc[runs['end'] - runs['start'] >= 25].copy()
    runs['resumption'] = runs['end'].add(1).map(pd.Series(sessions))
    tracked = market.loc[market['security_id'].isin(runs['security_id']) & market['observed_trade'],
                         ['security_id', 'trade_date', 'available_date']]
    runs = runs.merge(tracked, left_on=['security_id', 'resumption'], right_on=['security_id', 'trade_date'],
                      how='left', validate='many_to_one')
    exclusions, audit = {}, []
    for cutoff, _, effective, _ in schedule(sessions, end):
        if effective < HALT_RULE_START:
            continue
        cutoff_session = sessions.searchsorted(cutoff, side='right') - 1
        start_session = sessions.searchsorted(cutoff - pd.DateOffset(years=1))
        started = (runs['first_available'].le(effective) & runs['start'].le(cutoff_session)
                   & (runs['end'].clip(upper=cutoff_session) - runs['start']).ge(25))
        still_halted = runs['end'].ge(cutoff_session)
        resumed = (runs['trade_date'].gt(cutoff - pd.DateOffset(months=3))
                   & runs['trade_date'].le(cutoff) & runs['available_date'].le(effective))
        barred = runs.loc[started & runs['end'].ge(start_session) & (still_halted | resumed)]
        exclusions[effective] = pd.Index(barred['security_id'].unique())
        audit.append(pd.DataFrame({
            'security_id': barred['security_id'],
            'halt_start': barred['start'].map(pd.Series(sessions)),
            'halt_observed_through': barred['end'].clip(upper=cutoff_session).map(pd.Series(sessions)),
            'resumption_known_at_cutoff': barred['trade_date'].where(resumed.loc[barred.index]),
            'effective_date': effective, 'cutoff_date': cutoff,
        }))
    return exclusions, pd.concat(audit, ignore_index=True) if audit else pd.DataFrame()


def read_events(path, sessions, end):
    events = pd.read_csv(path, parse_dates=['known_date', 'effective_date'], dtype={'index_code': str})
    if events[['instrument_id', 'known_date', 'effective_date']].isna().any().any():
        raise ValueError(f'Missing company event identity or date in {path}')
    events = events.loc[events['effective_date'].le(end)]
    prices = events['terminal_price'].dropna()
    if (not np.isfinite(prices).all() or not prices.ge(0).all()
            or not events['known_date'].lt(events['effective_date']).all()
            or not events['effective_date'].isin(sessions).all()
            or events.duplicated(['instrument_id', 'effective_date']).any()):
        raise ValueError(f'Invalid company events in {path}')
    if 'index_code' in events and not events['index_code'].dropna().isin(['000852', '000905']).all():
        raise ValueError(f'Unsupported company event scope in {path}')
    return events


def audit_reference(paths, close_date):
    fields = ['index_code', 'weight_as_of', 'instrument_id', 'normalized_benchmark_weight']
    frames = [pd.read_parquet(path, columns=fields) for path in paths]
    reference = pd.concat(frames)
    reference['trade_date'] = pd.to_datetime(reference.pop('weight_as_of'))
    return reference.loc[reference['trade_date'].eq(close_date)].drop_duplicates(
        ['index_code', 'trade_date', 'instrument_id'])


def replay_variant(market, sessions, end, disclosures, ownership_equity, official,
                   reference, events, barred, label, output):
    reviews, temporary = reviews_from_stocks(market, sessions, end, None, events, barred)
    plans, _ = corrected_shares(reviews, disclosures, 'weight_reference_date', 'effective_date',
                                'raw_float_shares', 'dated_bands_shares', ownership_equity)
    moves = {}
    if not temporary.empty:
        if temporary['incoming'].isin(disclosures['instrument_id']).any():
            prior_dates = pd.Series(sessions[:-1], index=sessions[1:])
            temporary = temporary.assign(instrument_id=temporary['incoming'],
                                         reference_date=temporary['effective_date'].map(prior_dates))
            temporary, _ = corrected_shares(temporary, disclosures, 'reference_date', 'effective_date',
                                            'raw_float', 'dated_bands', ownership_equity)
        else:
            temporary = temporary.assign(start_shares=temporary['dated_bands'])
        moves = {key: list(group.itertuples(index=False)) for key, group in temporary.groupby(
            ['index_code', 'effective_date'])}
    reference = reference.loc[reference['index_code'].isin(plans['index_code'])]
    gaps = []
    returns, weights = calculate(market, plans, sessions, sessions[0], end, replacements=moves,
                                  audit_dates=reference['trade_date'].unique(), gap_audit=gaps)
    daily = compare(returns.assign(model=label), official)
    folder = output / label
    folder.mkdir()
    daily.to_csv(folder / 'daily.csv', index=False)
    plans.to_parquet(folder / 'reviews.parquet', index=False)
    metrics(daily).to_csv(folder / 'metrics.csv', index=False)
    if weights is not None:
        audit_membership(weights, reference).to_csv(folder / 'membership_overlap.csv', index=False)
    if not temporary.empty:
        temporary.to_csv(folder / 'temporary_replacements.csv', index=False)
    if gaps:
        pd.concat(gaps, ignore_index=True).to_csv(folder / 'valuation_gaps.csv', index=False)
    chart(daily.assign(model='dated_bands'), official, folder / 'nav_comparison.png')
    return daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('reports/rules_replay_v4'))
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_amount_verified_v1'))
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/free_float_v1'))
    parser.add_argument('--shareholders', type=Path, default=Path('config/free_float_holders.csv'))
    parser.add_argument('--holder-aliases', type=Path)
    parser.add_argument('--events', type=Path, default=Path('config/rules_delistings.csv'))
    parser.add_argument('--extended-events', type=Path)
    parser.add_argument('--experiments', nargs='+', choices=[
        'a_capital', 'a_capital_halts', 'a_capital_halts_events', 'events_only'])
    parser.add_argument('--official', type=Path, default=Path('reports/lifetime_v1/daily_nav.csv'))
    parser.add_argument('--audit-weights', type=Path, nargs='+', default=[Path('data/broad_v1/snapshots.parquet'),
                        Path('../enhancement/data/inception/20261125/complete_weight_snapshots.parquet')])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')
    mapping = pd.read_csv(args.shareholders)
    if args.holder_aliases is not None:
        aliases = pd.read_csv(args.holder_aliases)
        keys = ['instrument_id', 'holder_group']
        if aliases.merge(mapping[keys].drop_duplicates(), on=keys, how='left',
                         indicator=True)['_merge'].ne('both').any():
            raise ValueError('Each holder alias must reference an existing holder group')
        mapping = pd.concat([mapping, aliases[mapping.columns]], ignore_index=True)
    ownership_equity = read_equity(args.cache, mapping['instrument_id'].unique())
    disclosures = read_disclosures(args.cache, mapping, ownership_equity)
    experiments = args.experiments or ['a_capital', 'a_capital_halts']
    if args.experiments is None and args.extended_events is not None:
        experiments.append('a_capital_halts_events')
    uses_extension = {'a_capital_halts_events', 'events_only'}.intersection(experiments)
    if uses_extension and args.extended_events is None:
        parser.error('--extended-events is required for event experiments')
    stage = json.loads((args.baseline / 'manifest.json').read_bytes())
    manifest = json.loads((args.stocks / 'manifest.json').read_bytes())
    end = pd.Timestamp(stage['through'])
    market, stock_hash = load_market(args.stocks, pd.Timestamp(manifest['start_date']).year, end)
    if stock_hash != stage['stock_manifest_sha256']:
        raise ValueError('Stock dataset changed from the baseline')
    records, capital_source = capital_archive(args.capital)
    selection_stage = stage
    if 'capital' not in stage:
        selection_stage = json.loads((Path(stage['baseline']) / 'manifest.json').read_bytes())
    if capital_source['sha256'] != selection_stage['capital']['sha256']:
        raise ValueError('Capital archive changed from the baseline')
    market = attach_capital(market.loc[market['exchange'].isin(['sh', 'sz'])], records)
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    events = read_events(args.events, sessions, end)
    candidates = []
    extended = events
    if uses_extension:
        extension = read_events(args.extended_events, sessions, end)
        extended = pd.concat([events, extension], ignore_index=True)
        if extended.duplicated(['instrument_id', 'effective_date']).any():
            raise ValueError('Duplicate company events across input files')
    fields = ['index_code', 'trade_date', *[f'official_{basis}_{kind}' for basis in BASES for kind in ('return', 'nav')]]
    official = pd.read_csv(args.official, usecols=fields, dtype={'index_code': str}, parse_dates=['trade_date'])
    official = official.loc[official['trade_date'].le(end)]
    baseline = pd.read_csv(args.baseline / 'daily.csv', dtype={'index_code': str}, parse_dates=['trade_date'])
    reference = audit_reference(args.audit_weights, pd.Timestamp('2026-10-30'))
    args.output.mkdir(parents=True)
    if 'events_only' in experiments:
        candidates.append(('events_only', None, extended))
    rank_experiments = [label for label in dict.fromkeys(experiments) if label != 'events_only']
    configurations = {}
    if rank_experiments:
        configurations['a_capital'] = (None, events)
        equity_codes = [file.stem.removeprefix('equity-') for file in sorted(args.cache.glob('equity-*.json'))]
        equity_codes = [f'{"sh" if code.startswith("6") else "sz"}.{code}' for code in equity_codes]
        ranking_equity = read_equity(args.cache, equity_codes)
    if any(label != 'a_capital' for label in rank_experiments):
        barred, halts = halt_exclusions(market, sessions, end)
        halts.to_csv(args.output / 'halt_exclusions.csv', index=False)
        configurations.update(a_capital_halts=(barred, events), a_capital_halts_events=(barred, extended))
    candidates.extend((label, *configurations[label]) for label in rank_experiments)
    comparison, differences = [], []
    for label, exclusions, company_events in candidates:
        if rank_experiments and label == rank_experiments[0]:
            applied = apply_a_share_capital(market, ranking_equity)
            applied.to_csv(args.output / 'a_share_rank_coverage.csv', index=False)
        print(f'Rebuilding and replaying {label}', flush=True)
        daily = replay_variant(market, sessions, end, disclosures, ownership_equity, official, reference,
                               company_events, exclusions, label, args.output)
        paired, segments = paired_metrics(baseline, daily, baseline_model=BASELINE_MODEL, require_same_coverage=False)
        comparison.append(paired.assign(experiment=label))
        differences.append(segments.assign(experiment=label))
        print(paired.loc[paired['basis'].eq('total')].to_string(index=False), flush=True)
    pd.concat(comparison, ignore_index=True).to_csv(args.output / 'paired_tracking_error.csv', index=False)
    pd.concat(differences, ignore_index=True).to_csv(args.output / 'continuous_return_differences.csv', index=False)
    receipt = {'baseline': str(args.baseline), 'through': str(end.date()), 'experiments': experiments,
               'stock_manifest_sha256': stock_hash, 'capital': capital_source,
               'event_sha256': digest(args.events), 'holdings_sha256': digest(args.shareholders),
               'holder_aliases_sha256': digest(args.holder_aliases) if args.holder_aliases is not None else None,
               'benchmark_sha256': digest(args.official),
               'extended_event_sha256': digest(args.extended_events) if args.extended_events is not None else None,
               'capital_sources_sha256': {file.name: digest(file) for file in sorted(args.cache.glob('equity-*.json'))}}
    (args.output / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
