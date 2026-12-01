"""Build local index baskets with a fixed lookback and semiannual reviews."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.free_float import paired_metrics, read_disclosures, read_equity
from index_build.ownership_replay import recompute_weights, verified_events
from index_build.replication import RULES, attach_capital, calculate
from index_build.rules_replay import BASES, STARTS, WEIGHT_MODELS, audit_membership, chart, compare, metrics
from index_build.rules_replay import reviews_from_stocks, schedule, weight_inputs
from index_build.security_audit import CODE_CHANGES, STOCKS
from index_build.selection_replay import apply_a_share_capital, read_events
from index_build.sources import capital_archive, digest, load_market


MAIN_BASKETS = ('000300', '000905', '000852')
SHAREHOLDERS = ('free_float_holders.csv', 'free_float_holder_aliases.csv',
                'free_float_verified_holders.csv', 'free_float_verified_structural.csv')
ST_SOURCE = 'local_daily_is_st'


def st_events(market, sessions):
    states = market.loc[market['is_st'].isin([0, 1]),
                        ['security_id', 'trade_date', 'available_date', 'is_st']]
    change = states['is_st'].ne(states.groupby('security_id', sort=False)['is_st'].shift())
    states = states.loc[change].drop_duplicates(['security_id', 'available_date'], keep='last')
    months = pd.period_range(sessions[0], sessions[-1], freq='M').to_timestamp()
    second_fridays = months + pd.to_timedelta((4 - months.weekday) % 7 + 7, unit='D')
    positions = sessions.searchsorted(second_fridays, side='right')
    dates = sessions[positions[positions < len(sessions)]]
    flagged = states.loc[states['is_st'].eq(1), ['security_id', 'available_date']].copy()
    idx = dates.searchsorted(flagged['available_date'])
    flagged = flagged.loc[idx < len(dates)].assign(effective_date=dates[idx[idx < len(dates)]])
    flagged = flagged.sort_values('effective_date')
    status_at_effective = pd.merge_asof(flagged, states[['security_id', 'available_date', 'is_st']],
                                       by='security_id', left_on='effective_date', right_on='available_date',
                                       direction='backward')
    result = status_at_effective.loc[status_at_effective['is_st'].eq(1),
                                    ['security_id', 'effective_date', 'available_date_x']]
    return result.rename(columns={'security_id': 'instrument_id', 'available_date_x': 'known_date'}).assign(
        terminal_price=np.nan, source=ST_SOURCE, event_type='st')


def delist_events(path, market, sessions, code_links):
    fields = ['instrument_id', 'delisting_date', 'source']
    dates = pd.read_csv(path, usecols=fields, parse_dates=['delisting_date'])
    dates = dates.loc[dates['delisting_date'].between(sessions[0], sessions[-1])
                      & ~dates['instrument_id'].isin(code_links['prior_instrument_id'])]
    if dates.duplicated('instrument_id').any():
        raise ValueError('Delisting registry contains more than one termination per code')
    trades = market.loc[market['observed_trade']].groupby('instrument_id')['trade_date'].max()
    dates['local_last_trade'] = dates['instrument_id'].map(trades)
    # The list is a dated market fact for a historical replay. A stock trading after its
    # recorded termination requires an individual notice before it can be removed.
    valid = dates['local_last_trade'].notna() & dates['local_last_trade'].le(dates['delisting_date'])
    rejected = dates.loc[~valid]
    dates = dates.loc[valid].copy()
    first_exit = dates['delisting_date'].where(dates['delisting_date'].gt(dates['local_last_trade']),
                                              dates['local_last_trade'] + pd.Timedelta(days=1))
    pos = sessions.searchsorted(first_exit, side='left')
    usable = pos < len(sessions)
    result = dates.loc[usable, ['instrument_id', 'source']].assign(
        effective_date=sessions[pos[usable]], known_date=dates.loc[usable, 'delisting_date'],
        terminal_price=np.nan, event_type='delist')
    return result, rejected


def maintain_samples(events, previous, reserves, reference, effective):
    original = previous.copy()
    blocked = pd.Index(events['instrument_id'])
    positive = reference[['mark', 'circulating_shares', 'total_shares']].gt(0).all(axis=1)
    available = reference.index[positive & reference['observed_trade'] & reference['is_st'].eq(0)]
    parent_members = pd.Index([])
    for code in MAIN_BASKETS:
        if not len(previous[code]):
            continue
        # A constituent promoted to a larger basket creates a vacancy in the smaller one.
        remaining = previous[code].difference(blocked.union(parent_members), sort=False)
        count = len(previous[code]) - len(remaining)
        if count:
            candidates = reserves[code].difference(blocked.union(parent_members).union(remaining), sort=False)
            candidates = candidates[candidates.isin(available)]
            if len(candidates) < count:
                raise ValueError(f'No eligible local reserve for {code} on {effective.date()}')
            remaining = remaining.append(candidates[:count])
        previous[code] = remaining
        parent_members = parent_members.union(remaining)
    if len(previous['000906']):
        previous['000906'] = previous['000300'].union(previous['000905'])
    by_security = {row.instrument_id: row for row in events.itertuples(index=False)}
    rows = []
    for code, old_members in original.items():
        adds = previous[code].difference(old_members, sort=False)
        drops = old_members.difference(previous[code], sort=False)
        for outgoing, incoming in zip(drops, adds, strict=True):
            destination = pd.Index([incoming])
            units = {model: weight_inputs(destination, reference, effective, model)[1].iat[0] for model in WEIGHT_MODELS}
            event = by_security.get(outgoing)
            rows.append({'index_code': code, 'effective_date': effective, 'outgoing': outgoing, 'incoming': incoming,
                         'reference_price': reference.at[incoming, 'mark'],
                         'terminal_price': event.terminal_price if event is not None else np.nan,
                         'source': event.source if event is not None else 'promotion_to_parent',
                         'event_type': event.event_type if event is not None else 'promotion', **units})
    return rows


def reference_constituents(paths, code_links):
    fields = ['index_code', 'weight_as_of', 'instrument_id', 'normalized_benchmark_weight']
    rows = pd.concat([pd.read_parquet(path, columns=fields) for path in paths], ignore_index=True)
    rows = rows.loc[rows['index_code'].isin([*MAIN_BASKETS, '000906'])].copy()
    rows['trade_date'] = pd.to_datetime(rows.pop('weight_as_of'))
    rows = rows.loc[rows['trade_date'].ge(pd.to_datetime(rows['index_code'].map(STARTS)))]
    rows['instrument_id'] = rows['instrument_id'].replace(
        dict(zip(code_links['new_instrument_id'], code_links['prior_instrument_id'], strict=True)))
    rows = rows.drop_duplicates(['index_code', 'trade_date', 'instrument_id'])
    counts = rows.groupby(['index_code', 'trade_date'])['normalized_benchmark_weight'].agg(['size', 'sum', 'min'])
    expected = counts.index.get_level_values('index_code').map({'000300': 300, '000905': 500, '000906': 800, '000852': 1000})
    valid = counts.loc[counts['size'].eq(expected) & counts['sum'].between(.995, 1.005) & counts['min'].gt(0)].reset_index()
    # Take a common snapshot in each available June/December and the latest audit close.
    latest = valid.loc[valid['trade_date'].le(pd.Timestamp('2026-10-30'))].copy()
    semiannual = latest.loc[latest['trade_date'].dt.month.isin([6, 12])].assign(
        month=lambda df: df['trade_date'].dt.to_period('M'))
    semiannual = semiannual.sort_values('trade_date').drop_duplicates(['index_code', 'month'], keep='last')
    keys = ['index_code', 'trade_date']
    chosen = pd.concat([semiannual[keys], latest.loc[latest['trade_date'].eq('2026-10-30'), keys]]).drop_duplicates()
    return rows.merge(chosen, on=keys, validate='many_to_one')


def compare_windows(models, output):
    if len(models) < 2:
        return
    control = max(models)
    paired, cumulative = [], []
    for months, daily in sorted(models.items()):
        if months == control:
            continue
        p, c = paired_metrics(models[control], daily, baseline_model=f'lookback_{control:02d}',
                              require_same_coverage=False)
        paired.append(p.assign(baseline_months=control, selection_months=months))
        cumulative.append(c.assign(baseline_months=control, selection_months=months))
    pd.concat(paired).to_csv(output / 'paired_tracking_error.csv', index=False)
    pd.concat(cumulative).to_csv(output / 'continuous_return_differences.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stocks', type=Path, default=STOCKS)
    parser.add_argument('--identity-audit', type=Path, default=Path('reports/security_identity_v1'))
    parser.add_argument('--code-links', type=Path, default=CODE_CHANGES)
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--cache', type=Path, default=Path('data/free_float_v2'))
    parser.add_argument('--delistings', type=Path, required=True)
    parser.add_argument('--end', type=pd.Timestamp)
    parser.add_argument('--selection-months', type=int, nargs='+', default=[4, 12])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or any(m < 1 for m in args.selection_months):
        parser.error('Supply a new output directory and positive lookback months')
    identity = json.loads((args.identity_audit / 'manifest.json').read_bytes())
    if (identity['stock_manifest_sha256'] != digest(args.stocks / 'manifest.json')
            or identity['code_changes_sha256'] != digest(args.code_links)):
        raise ValueError('Identity audit does not match these stock and code inputs')
    code_links = pd.read_csv(args.code_links, parse_dates=['effective_date'])
    end = pd.Timestamp(identity['through'])
    if args.end is not None:
        end = min(end, args.end)
    core = Path('config/rules_delistings.csv')
    extension = Path('config/rules_company_events.csv')
    delist_overrides = Path('config/fixed_window_delisting_overrides.csv')
    owner_sources = [Path('config') / name for name in SHAREHOLDERS]
    event_holdings = Path('config/free_float_verified_events_followup.csv')
    market, stock_hash = load_market(args.stocks, pd.Timestamp(identity['start']).year, end)
    raw_capital, capital_source = capital_archive(args.capital)
    market = attach_capital(market.loc[market['exchange'].isin(['sh', 'sz'])], raw_capital)
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    st = st_events(market, sessions)
    delists, rejected = delist_events(args.delistings, market, sessions, code_links)
    documented = pd.concat([read_events(p, sessions, end) for p in (core, extension, delist_overrides)],
                           ignore_index=True)
    documented = documented.assign(event_type=np.where(documented['instrument_id'].eq('sh.600079'), 'st', 'delist'))
    doc_delists = documented.loc[documented['event_type'].eq('delist'), 'instrument_id']
    delists = delists.loc[~delists['instrument_id'].isin(doc_delists)]
    events = pd.concat([documented, delists, st], ignore_index=True).drop_duplicates(
        ['instrument_id', 'effective_date'], keep='first')
    events['instrument_id'] = events['instrument_id'].replace(
        dict(zip(code_links['new_instrument_id'], code_links['prior_instrument_id'], strict=True)))
    collisions = events.loc[events['terminal_price'].notna()
                            & events['effective_date'].isin([day for _, _, day, _ in schedule(sessions, end)])]
    if not collisions.empty:
        raise ValueError('A documented terminal price shares a scheduled review date')
    fields = ['instrument_id', 'holder_group', 'name_pattern']
    mapping = pd.concat([pd.read_csv(p, usecols=fields) for p in owner_sources], ignore_index=True)
    codes = sorted({f'{"sh" if p.stem.startswith("equity-6") else "sz"}.{p.stem[-6:]}'
                    for p in args.cache.glob('equity-*.json')})
    equity = read_equity(args.cache, codes)
    aliases = []
    shareholders = read_disclosures(args.cache, mapping, equity, holder_ids=True, identity_audit=aliases)
    shareholders = pd.concat([shareholders, verified_events(event_holdings)]).sort_values(
        ['instrument_id', 'report_date', 'available_date'])
    applied = apply_a_share_capital(market, equity)
    benchmarks = Path('reports/lifetime_v1/daily_nav.csv')
    cols = ['index_code', 'trade_date', *[f'official_{basis}_{kind}' for basis in BASES for kind in ('nav', 'return')]]
    official = pd.read_csv(benchmarks, usecols=cols, dtype={'index_code': str}, parse_dates=['trade_date'])
    official = official.loc[official['trade_date'].le(end) & official['index_code'].isin([*MAIN_BASKETS, '000906'])]
    reference_paths = [Path('data/broad_v1/snapshots.parquet'),
                       Path('../Index-Enhance/data/inception/20261125/complete_weight_snapshots.parquet')]
    reference = reference_constituents(reference_paths, code_links)
    reference = reference.loc[reference['trade_date'].le(end)]
    args.output.mkdir(parents=True)
    events.to_csv(args.output / 'input_events.csv', index=False)
    rejected.to_csv(args.output / 'unmatched_delistings.csv', index=False)
    if aliases:
        pd.concat(aliases).to_csv(args.output / 'holder_aliases_used_for_matching.csv', index=False)
    applied.to_csv(args.output / 'a_share_rank_coverage.csv', index=False)
    models = {}
    for months in dict.fromkeys(args.selection_months):
        label = f'lookback_{months:02d}'
        print(f'Rebuilding {label}', flush=True)
        candidates = []
        reviews, temporary = reviews_from_stocks(market, sessions, end, None, events,
                                                 selection_months=months, event_handler=maintain_samples,
                                                 candidate_audit=candidates)
        plans, owner_audit, moves, revised, _ = recompute_weights(
            reviews, temporary, shareholders, equity, sessions, published_capital=True)
        if not revised.empty:
            move_key = ['index_code', 'effective_date', 'outgoing']
            revised = revised.merge(temporary[[*move_key, 'event_type']], on=move_key, validate='one_to_one')
        positions = plans['valuation_price'] * plans['start_shares']
        plans['target_weight'] = positions / positions.groupby([plans['index_code'], plans['effective_date']]).transform('sum')
        gaps, exits = [], []
        returns, weights = calculate(market, plans, sessions, sessions[0], end, replacements=moves,
                                      gap_audit=gaps, audit_dates=reference['trade_date'].unique(), exit_audit=exits)
        daily = compare(returns.assign(model=label), official)
        models[months] = daily
        folder = args.output / label
        folder.mkdir()
        daily.to_csv(folder / 'daily.csv', index=False)
        plans.to_parquet(folder / 'reviews.parquet', index=False)
        pd.concat(candidates).to_parquet(folder / 'candidate_pools.parquet', index=False)
        metrics(daily).to_csv(folder / 'metrics.csv', index=False)
        revised.to_csv(folder / 'temporary_replacements.csv', index=False)
        owner_audit.to_csv(folder / 'disclosure_usage.csv', index=False)
        pd.DataFrame(exits).to_csv(folder / 'exit_impact.csv', index=False)
        weights = weights.assign(instrument_id=weights['security_id'])
        if gaps:
            pd.concat(gaps).to_csv(folder / 'valuation_gaps.csv', index=False)
        audit_membership(weights, reference).to_csv(folder / 'membership_overlap.csv', index=False)
        chart(daily.assign(model='dated_bands'), official, folder / 'nav_comparison.png')
        print(metrics(daily).loc[lambda x: x['basis'].eq('total')].to_string(index=False), flush=True)
    compare_windows(models, args.output)
    sources = [core, extension, delist_overrides, event_holdings, args.delistings, args.code_links,
               benchmarks, *owner_sources, *reference_paths]
    receipt = {'selection_months': args.selection_months, 'review_months': 6, 'through': str(end.date()),
               'capital': capital_source, 'stock_manifest_sha256': stock_hash, 'identity': identity,
               'inputs_sha256': {str(f): digest(f) for f in sources},
               'capital_cache_sha256': {f.name: digest(f) for f in sorted(args.cache.glob('equity-*.json'))},
               'holder_cache_sha256': {f'holders-{c[-6:]}.json': digest(args.cache / f'holders-{c[-6:]}.json')
                                       for c in sorted(mapping['instrument_id'].unique())}}
    (args.output / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
