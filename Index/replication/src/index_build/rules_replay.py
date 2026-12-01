"""Construct wide-market indices from dated local equity inputs and public rules."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure

from index_build.broad_replay import a50_caps
from index_build.lifetime_archive_replay import load_snapshots
from index_build.lifetime_coverage import INDICES
from index_build.replication import RULES, attach_capital, banded_shares, calculate, eligible, review_dates, select
from index_build.sources import capital_archive, digest, load_market


STARTS = {'000300': '2007-01-04', '000905': '2007-01-15', '000906': '2007-01-15',
          '000852': '2014-10-17', '930050': '2024-01-02'}
INITIAL_CUTOFFS = {'000300': '2006-10-31', '000905': '2006-10-31', '000852': '2014-08-31',
                   '930050': '2023-11-30'}
PARENTS = ['000300', '000905']
LONG_RULE_START = pd.Timestamp('2013-12-16')
NEW_BANDS = pd.Timestamp('2015-06-15')
BASES = ('price', 'total')
WEIGHT_MODELS = ('raw_float', 'dated_bands')


def schedule(sessions, end):
    scheduled = {}
    first = pd.Timestamp(STARTS['000300'])
    for year in range(first.year, LONG_RULE_START.year + 1):
        for month, cutoff_month in ((1, 10), (7, 4)):
            first_of_month = pd.Timestamp(year, month, 1)
            pos = sessions.searchsorted(first_of_month)
            if pos < len(sessions) and first <= sessions[pos] < LONG_RULE_START:
                cutoff_year = year - int(month == 1)
                cutoff = pd.Timestamp(cutoff_year, cutoff_month, 1) + pd.offsets.MonthEnd()
                scheduled[sessions[pos]] = cutoff, True
    if end >= LONG_RULE_START:
        for cutoff, _, date in review_dates(sessions, LONG_RULE_START, end):
            if date >= LONG_RULE_START:
                scheduled[date] = cutoff, True
    for code, date in STARTS.items():
        if code in INITIAL_CUTOFFS:
            scheduled[pd.Timestamp(date)] = pd.Timestamp(INITIAL_CUTOFFS[code]), code == '000300'
    return [(cutoff, sessions[sessions.get_loc(day) - 1], day, regular)
            for day, (cutoff, regular) in sorted(scheduled.items()) if day <= end]


def rankings(market, first_trade, cutoff, effective, months=12):
    start = cutoff + pd.Timedelta(days=1) - pd.DateOffset(months=months)
    history = market.loc[market['trade_date'].between(start, cutoff) & market['available_date'].le(effective)]
    latest = history.groupby('security_id', sort=False).tail(1).set_index('security_id')
    sample = history.loc[history['observed_sessions'].ge(6)]
    result = sample.groupby('security_id', sort=False).agg(
        avg_size=('size', 'mean'), avg_amount=('daily_amount', 'mean'), avg_float_size=('float_size', 'mean'),
        size_observations=('size', 'count'),
    )
    result = result.join(latest[['instrument_id', 'exchange', 'is_st', 'circulating_shares']])
    available = (result['avg_size'].gt(0) & result['avg_amount'].gt(0) & result['size_observations'].ge(5))
    result = result.loc[available & result['exchange'].isin(['sh', 'sz'])]
    result['first_trade'] = first_trade
    result['growth'] = result['instrument_id'].str.startswith('sz.30')
    result['star'] = result['instrument_id'].str.startswith(('sh.688', 'sh.689'))
    return result.sort_index().sort_values('avg_size', ascending=False, kind='stable')


def a50_members(ranking, signals):
    ranked = ranking.join(signals, on='instrument_id', validate='one_to_one')
    fields = ['sector_l2', 'sector_l3', 'esg_eligible', 'connect_eligible']
    if ranked[fields].isna().any().any():
        raise ValueError('A50 requires complete dated CSI industry, ESG and Connect screens for the eligible universe')
    liquid = ranked.sort_values('avg_amount', ascending=False, kind='stable').head(int(len(ranked) * .9))
    candidates = liquid.loc[liquid['esg_eligible']].sort_values('avg_float_size', ascending=False, kind='stable')
    leaders = candidates.drop_duplicates('sector_l3')
    leaders = leaders.loc[leaders['connect_eligible'] & leaders.index.isin(ranked.head(300).index)]
    guaranteed = leaders.drop_duplicates('sector_l2')
    if not len(guaranteed) <= 50 <= len(leaders):
        raise ValueError(f'A50 screen produced {len(leaders)} qualified industry leaders')
    return guaranteed.index.append(leaders.index.difference(guaranteed.index, sort=False))[:50]


def select_review(ranking, previous, codes, cutoff, effective, a50_signals, suspended_entries=None,
                  *, all_reserves=False, candidate_audit=None):
    selected = {}
    reserves = {}
    for code in codes:
        if code == '000906':
            members = selected.get('000300', previous['000300']).union(selected.get('000905', previous['000905']))
            if len(members) != 800:
                raise ValueError(f'CSI 800 parent baskets overlap on {effective.date()}')
        elif code == '930050':
            universe = eligible(ranking, code, cutoff)
            signals = a50_signals.loc[a50_signals['cutoff_date'].eq(cutoff)
                                     & a50_signals['available_date'].le(effective)]
            members = a50_members(universe, signals.set_index('instrument_id')[[
                'sector_l2', 'sector_l3', 'esg_eligible', 'connect_eligible']])
        else:
            # The 2014 launch kept the ordinary one-quarter listing rule for all Shanghai/Shenzhen A-shares.
            universe = eligible(ranking, code, cutoff)
            if code == '000852' and effective < pd.Timestamp('2023-12-11'):
                old_enough = (ranking['first_trade'].lt(cutoff - pd.DateOffset(months=3))
                              | ranking.index.isin(ranking.head(30).index))
                universe = ranking.loc[old_enough & ranking['is_st'].eq(0) & ranking['circulating_shares'].gt(0)]
            if code != '000300':
                parents = PARENTS if code == '000852' else ['000300']
                excluded = universe.head(300).index
                for parent in parents:
                    excluded = excluded.union(selected.get(parent, previous[parent]))
                universe = universe.drop(index=excluded, errors='ignore')
            if suspended_entries is not None:
                barred = suspended_entries.difference(previous[code])
                universe = universe.drop(index=barred, errors='ignore')
            rule = RULES[code]
            if code == '000852' and effective < pd.Timestamp('2023-12-11'):
                rule = replace(rule, incumbent_liquidity=rule.liquidity)
            members = select(universe, rule, previous[code]).index
            if code in ('000905', '000852') or all_reserves:
                liquid = universe.sort_values('avg_amount', ascending=False, kind='stable')
                eligible_reserves = liquid.iloc[:int(len(liquid) * rule.liquidity)].index
                reserves[code] = universe.index[universe.index.isin(eligible_reserves)].difference(
                    members, sort=False)
                if not all_reserves:
                    reserves[code] = reserves[code][:rule.count // 20]
            if candidate_audit is not None:
                candidate_audit.append(universe[['instrument_id', 'avg_size', 'avg_amount']].assign(
                    index_code=code, cutoff_date=cutoff, effective_date=effective,
                    selected=universe.index.isin(members), reserve=universe.index.isin(reserves.get(code, []))
                ).rename_axis('security_id').reset_index())
        selected[code] = members
    return selected, reserves


def weight_inputs(members, marks, effective, model):
    chosen = marks.reindex(members)
    circulating, total = chosen['circulating_shares'], chosen['total_shares']
    shares = circulating
    if model == 'dated_bands':
        shares = banded_shares(circulating, total)
        if effective < NEW_BANDS:
            ratio = (circulating / total).round(10)
            shares = pd.Series(np.where(ratio <= .10, circulating, total * np.ceil(ratio * 10) / 10),
                               index=members).where(ratio <= .80, total)
    cap = shares * chosen['mark']
    if not np.isfinite(cap).all() or not cap.gt(0).all():
        raise ValueError(f'Missing selection price or capital on {effective.date()}')
    return cap, shares


def temporary_replacements(events, previous, reserves, reference, effective):
    changes = []
    available = reference['observed_trade'] & reference['is_st'].eq(0)
    available = reference.index[available]

    def replace_sample(code, outgoing, source, terminal_price):
        held = previous[code].union(previous['000300']).union(previous['000905'])
        candidates = reserves.get(code, pd.Index([])).difference(held, sort=False)
        candidates = candidates[candidates.isin(available)]
        if not len(candidates):
            raise ValueError(f'No local reserve for {code} {outgoing} on {effective.date()}')
        incoming = candidates[0]
        reserves[code] = reserves[code].difference([incoming], sort=False)
        destination = pd.Index([incoming])
        shares = {model: weight_inputs(destination, reference, effective, model)[1].iat[0] for model in WEIGHT_MODELS}
        change = {'index_code': code, 'effective_date': effective, 'outgoing': outgoing,
                  'incoming': incoming, 'reference_price': reference.at[incoming, 'mark'],
                  'terminal_price': terminal_price, 'source': source, **shares}
        changes.append(change)
        previous[code] = previous[code].difference([outgoing], sort=False).append(destination)
        if code == '000905':
            previous['000906'] = previous['000300'].union(previous['000905'])
            changes.append(dict(change, index_code='000906'))
        return incoming

    for event in events.itertuples(index=False):
        scope = getattr(event, 'index_code', None)
        code = '000852' if pd.isna(scope) else scope
        if event.instrument_id not in previous[code]:
            continue
        incoming = replace_sample(code, event.instrument_id, event.source, event.terminal_price)
        if code == '000905' and incoming in previous['000852']:
            replace_sample('000852', incoming, event.source, np.nan)
    return changes


def reviews_from_stocks(market, sessions, end, a50_signals, events, suspended_entries=None, *,
                        selection_months=12, event_handler=None, candidate_audit=None):
    first_trade = market.loc[market['observed_trade']].groupby('security_id')['trade_date'].min()
    # A share structure already observed before the first bar provides evidence that this is an older listing.
    local_start = sessions.min()
    first_trade.loc[first_trade.eq(local_start)] = local_start - pd.DateOffset(years=1)
    market['float_size'] = market['mark'] * market['circulating_shares']
    active = [code for code in STARTS if code != '930050' or a50_signals is not None]
    previous = {code: pd.Index([], name='security_id') for code in active}
    output, temporary = [], []
    reserves = {}
    dated_events = {day: rows for day, rows in events.groupby('effective_date')}
    assessments = {day: (cutoff, prior, regular) for cutoff, prior, day, regular in schedule(sessions, end)}
    for effective in sorted(assessments.keys() | dated_events.keys()):
        prior = sessions[sessions.get_loc(effective) - 1]
        reference = market.loc[market['trade_date'].eq(prior)
                               & market['available_date'].le(effective)].set_index('security_id')
        if effective in dated_events:
            if effective in assessments:
                if event_handler is None:
                    raise ValueError(f'Temporary event shares a scheduled review date: {effective.date()}')
            else:
                maintain = event_handler or temporary_replacements
                temporary.extend(maintain(dated_events[effective], previous, reserves, reference, effective))
                continue
        cutoff, _, regular = assessments[effective]
        codes = [code for code in active if effective >= pd.Timestamp(STARTS[code])
                 and (regular or effective == pd.Timestamp(STARTS[code]))]
        if not codes:
            continue
        ranking = rankings(market, first_trade, cutoff, effective, selection_months)
        valid = reference[['mark', 'circulating_shares', 'total_shares']].gt(0).all(axis=1)
        ranking = ranking.loc[ranking.index.isin(reference.index[valid])]
        if event_handler is not None:
            excluded = reference.index[reference['is_st'].eq(1)]
            if effective in dated_events:
                rows = dated_events[effective]
                excluded = excluded.union(rows['instrument_id'])
            ranking = ranking.drop(index=excluded, errors='ignore')
        barred = suspended_entries.get(effective) if suspended_entries is not None else None
        selected, new_reserves = select_review(
            ranking, previous, codes, cutoff, effective, a50_signals, barred,
            all_reserves=event_handler is not None, candidate_audit=candidate_audit)
        reserves.update(new_reserves)
        print(f'{effective.date()}: {len(ranking):,} ranked stocks, {len(selected)} baskets', flush=True)
        for code, members in selected.items():
            inputs = {}
            for model in WEIGHT_MODELS:
                cap, shares = weight_inputs(members, reference, effective, model)
                weights = cap / cap.sum()
                if code == '930050':
                    weights = a50_caps(cap)
                    shares = weights * cap.sum() / reference.loc[members, 'mark']
                inputs[model] = weights
                inputs[f'{model}_shares'] = shares
            frame = pd.DataFrame({
                'index_code': code, 'cutoff_date': cutoff, 'weight_reference_date': prior,
                'effective_date': effective, 'instrument_id': reference.loc[members, 'instrument_id'],
                'incumbent': members.isin(previous[code]), 'valuation_price': reference.loc[members, 'mark'],
                **inputs,
            })
            output.append(frame.rename_axis('security_id').reset_index())
        previous.update(selected)
    return pd.concat(output, ignore_index=True), pd.DataFrame(temporary)


def read_a50_signals(path):
    result = pd.read_csv(path, dtype={'instrument_id': str, 'sector_l2': str, 'sector_l3': str,
                                    'esg_eligible': 'boolean', 'connect_eligible': 'boolean'},
                         parse_dates=['cutoff_date', 'available_date'])
    if (result.duplicated(['cutoff_date', 'instrument_id']).any()
            or not result['cutoff_date'].le(result['available_date']).all()):
        raise ValueError('Invalid A50 screen dates or duplicate rows')
    return result


def compare(returns, official):
    daily = returns.merge(official, on=['index_code', 'trade_date'], how='left', validate='many_to_one')
    output = []
    for (code, model), frame in daily.groupby(['index_code', 'model'], sort=False):
        start = pd.Timestamp(STARTS[code])
        frame = frame.loc[frame['trade_date'].ge(start)].sort_values('trade_date').copy()
        frame['input_issue'] = frame['missing_weight'].gt(1e-12) | frame['unclassified_action_weight'].gt(1e-12)
        anchor = frame['trade_date'].eq(start)
        for basis in BASES:
            column = f'{basis}_return'
            invalid = frame['missing_weight'].gt(1e-12) | anchor
            if basis == 'price':
                invalid |= frame['unclassified_action_weight'].gt(1e-12)
            frame[column] = frame[column].mask(invalid)
            nav = (1 + frame[column]).where(frame[column].notna() | anchor, np.nan).mask(anchor, 1)
            frame[f'{basis}_nav'] = nav.cumprod(skipna=False) * 100
            observed = frame[column].notna()
            segment_keys = (observed & ~observed.shift(fill_value=False)).cumsum().where(observed)
            frame[f'{basis}_segment'] = segment_keys.astype('Int64')
            frame[f'{basis}_segment_nav'] = ((1 + frame[column]).groupby(segment_keys).cumprod() * 100)
            reference_close = frame[f'official_{basis}_nav'].shift()
            if frame['trade_date'].iat[0] != pd.Timestamp(INDICES[code][1]):
                reference_close = reference_close / frame[f'official_{basis}_nav'].iat[0] * 100
            scales = reference_close.where(observed & ~observed.shift(fill_value=False)).ffill()
            frame[f'{basis}_plot_nav'] = frame[f'{basis}_segment_nav'] * scales / 100
            frame[f'{basis}_active'] = frame[column] - frame[f'official_{basis}_return']
            for length in (63, 126):
                frame[f'{basis}_te_{length}'] = frame[f'{basis}_active'].rolling(length).std() * np.sqrt(252)
        output.append(frame)
    return pd.concat(output, ignore_index=True)


def metrics(daily):
    output = []
    for (code, model), frame in daily.groupby(['index_code', 'model'], sort=False):
        for basis in BASES:
            subset = frame.iloc[1:]
            error = subset[f'{basis}_active']
            windows = [subset[f'{basis}_te_{length}'].max() for length in (63, 126)]
            count = error.count()
            te = error.std() * np.sqrt(252)
            output.append({
                'index_code': code, 'model': model, 'basis': basis, 'anchor': frame['trade_date'].iat[0],
                'through': frame['trade_date'].iat[-1], 'expected_returns': len(subset), 'comparable_returns': count,
                'gaps': len(subset) - count, 'annual_te': te, 'peak_63_te': windows[0], 'peak_126_te': windows[1],
                'passes_lifetime': (frame['trade_date'].iat[0] == pd.Timestamp(INDICES[code][1])
                                    and count == len(subset) and np.isfinite([te, *windows]).all()
                                    and max([te, *windows]) <= .005),
            })
    return pd.DataFrame(output)


def chart(daily, official, output):
    codes_with_data = set(daily['index_code']).union(official['index_code'])
    indices = [(code, entry) for code, entry in INDICES.items() if code in codes_with_data]
    rows = (len(indices) + 1) // 2
    figure = Figure(figsize=(11, 3 * rows))
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, 2).flatten()
    figure.subplots_adjust(left=.08, right=.97, bottom=.15, top=.92, hspace=.45, wspace=.24)
    for (code, (name, _, _)), axis in zip(indices, axes):
        benchmark = official.loc[official['index_code'].eq(code)].sort_values('trade_date')
        live = daily.loc[daily['index_code'].eq(code) & daily['model'].eq('dated_bands')].sort_values('trade_date')
        if code == '000300':
            benchmark = benchmark.loc[benchmark['trade_date'].ge(pd.Timestamp(STARTS[code]))]
        if not benchmark.empty:
            level = benchmark['official_total_nav']
            axis.plot(benchmark['trade_date'], level / level.iat[0] * 100, color='#656f77',
                      label='Official total return', linewidth=1)
        axis.plot([], [], color='#156891', label='Local rule-based returns, shown in segments', linewidth=1.4)
        if not live.empty:
            for _, segment in live.groupby('total_segment'):
                axis.plot(segment['trade_date'], segment['total_plot_nav'], color='#156891', linewidth=1.4,
                          marker='.' if len(segment) == 1 else None)
            gaps = live.iloc[1:].loc[live['total_return'].isna(), 'trade_date']
            axis.plot(gaps, np.full(len(gaps), .018), '|', color='#af644e', label='Missing local returns',
                      transform=axis.get_xaxis_transform(), markersize=4)
        axis.set_title(f'{name} ({code})', loc='left')
        axis.grid(axis='y', alpha=.3)
        axis.xaxis.set_major_locator(YearLocator(1 if code == '930050' else 2))
        axis.xaxis.set_major_formatter(DateFormatter('%Y'))
    lines, labels = axes[0].get_legend_handles_labels()
    if len(indices) < len(axes):
        axes[-1].axis('off')
        axes[-1].legend(lines, labels, loc='center left', frameon=False)
    else:
        figure.legend(lines, labels, loc='lower center', bbox_to_anchor=(.5, .025), ncol=3, frameon=False)
    figure.savefig(output, dpi=145)


def audit_membership(weights, reference):
    left = weights[['index_code', 'trade_date', 'instrument_id', 'replica_weight']]
    match = left.merge(reference[['index_code', 'trade_date', 'instrument_id', 'normalized_benchmark_weight']],
                       on=['index_code', 'trade_date', 'instrument_id'], how='outer', validate='one_to_one')
    match['common'] = match['replica_weight'].notna() & match['normalized_benchmark_weight'].notna()
    match['official'] = match['normalized_benchmark_weight'].notna()
    match['absolute_weight_error'] = (match['replica_weight'].fillna(0)
                                      - match['normalized_benchmark_weight'].fillna(0)).abs()
    audit = match.groupby(['index_code', 'trade_date'], as_index=False).agg(
        overlap_count=('common', 'sum'), reference_count=('official', 'sum'),
        absolute_weight_error=('absolute_weight_error', 'sum'),
    )
    return audit.loc[audit['reference_count'].gt(0)].assign(
        overlap=lambda d: d['overlap_count'] / d['reference_count'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_amount_verified_v1'))
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--official', type=Path, default=Path('reports/lifetime_v1/daily_nav.csv'))
    parser.add_argument('--a50-screen', type=Path)
    parser.add_argument('--audit-weights', type=Path, nargs='*', default=[])
    parser.add_argument('--audit-month-end-cache', type=Path)
    parser.add_argument('--company-events', type=Path, default=Path('config/rules_delistings.csv'))
    parser.add_argument('--regular-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--end', type=pd.Timestamp)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')
    manifest_path = args.stocks / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    start = pd.Timestamp(manifest['start_date'])
    last_local = pd.Timestamp(manifest['end_date'])
    end = min(args.end, last_local) if args.end is not None else last_local
    capital, source = capital_archive(args.capital)
    market, stock_hash = load_market(args.stocks, start.year, end)
    market = market.loc[market['exchange'].isin(['sh', 'sz'])]
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    market = attach_capital(market, capital)
    del capital
    signals = read_a50_signals(args.a50_screen) if args.a50_screen is not None else None
    events = pd.read_csv(args.company_events, parse_dates=['effective_date', 'known_date'],
                         dtype={'index_code': str})
    events = events.loc[events['effective_date'].le(end)]
    if args.regular_only:
        events = events.iloc[:0]
    terminal_prices = events['terminal_price'].dropna()
    if (events[['known_date', 'effective_date', 'instrument_id']].isna().any().any()
            or not np.isfinite(terminal_prices).all() or not terminal_prices.ge(0).all()
            or events['known_date'].ge(events['effective_date']).any()
            or not events['effective_date'].isin(sessions).all()
            or events.duplicated(['effective_date', 'instrument_id']).any()):
        raise ValueError('Unavailable or duplicate company event')
    if 'index_code' in events and not events['index_code'].dropna().isin(['000852', '000905']).all():
        raise ValueError('Unsupported company event scope')
    reviews, temporary = reviews_from_stocks(market, sessions, end, signals, events)
    reviews = reviews.loc[reviews['effective_date'].le(end)]

    # Reconstruct first, then use any dated official basket only for the post-hoc overlap audit.
    fields = ['index_code', 'weight_as_of', 'instrument_id', 'normalized_benchmark_weight']
    references = [pd.read_parquet(path, columns=fields) for path in args.audit_weights]
    if args.audit_month_end_cache is not None:
        early, _ = load_snapshots(args.audit_month_end_cache, set(sessions.strftime('%Y-%m-%d')),
                                  {'000905': '2023-12-31', '000906': '2023-12-31'})
        dates_by_code = early[['index_code', 'weight_as_of']].drop_duplicates().sort_values('weight_as_of')
        dates_by_code['month'] = dates_by_code['weight_as_of'].str[:7]
        month_ends = dates_by_code.drop_duplicates(['index_code', 'month'], keep='last')
        references.append(early[fields].merge(month_ends[fields[:2]], on=fields[:2], validate='many_to_one'))
    reference = pd.DataFrame()
    audit_dates = []
    if references:
        reference = pd.concat(references)
        reference['trade_date'] = pd.to_datetime(reference.pop('weight_as_of'))
        reference = reference.sort_values('trade_date').drop_duplicates(['index_code', 'trade_date', 'instrument_id'])
        reference = reference.loc[reference['trade_date'].le(end) & reference['index_code'].isin(reviews['index_code'])]
        reference = reference.loc[reference['trade_date'].ge(reference['index_code'].map(
            {code: pd.Timestamp(day) for code, day in STARTS.items()}))]
        audit_dates = reference['trade_date'].unique()
    frames, gap_audit, weight_audit = [], [], None
    for model in WEIGHT_MODELS:
        print(f'Replaying {model} from local equity prices', flush=True)
        plans = reviews.assign(start_shares=reviews[f'{model}_shares'])
        moves = {}
        if not temporary.empty:
            rows = temporary.assign(start_shares=temporary[model])
            moves = {key: list(group.itertuples(index=False)) for key, group in rows.groupby(
                ['index_code', 'effective_date'])}
        dates = audit_dates if model == 'dated_bands' and len(audit_dates) else None
        returns, snapshot = calculate(market, plans, sessions, sessions[0], end, audit_dates=dates,
                                      gap_audit=gap_audit if model == 'dated_bands' else None, replacements=moves)
        frames.append(returns.assign(model=model))
        if snapshot is not None:
            weight_audit = audit_membership(snapshot, reference)
    fields = ['index_code', 'trade_date', *[f'official_{basis}_{field}' for basis in BASES for field in ('nav', 'return')]]
    official = pd.read_csv(args.official, usecols=fields, parse_dates=['trade_date'], dtype={'index_code': str})
    official = official.loc[official['trade_date'].le(end)]
    daily = compare(pd.concat(frames, ignore_index=True), official)
    stats = metrics(daily)
    args.output.mkdir(parents=True)
    daily.to_csv(args.output / 'daily.csv', index=False)
    reviews.to_parquet(args.output / 'reviews.parquet', index=False)
    stats.to_csv(args.output / 'metrics.csv', index=False)
    if weight_audit is not None:
        weight_audit.to_csv(args.output / 'membership_overlap.csv', index=False)
    if gap_audit:
        pd.concat(gap_audit, ignore_index=True).to_csv(args.output / 'valuation_gaps.csv', index=False)
    if not temporary.empty:
        temporary.to_csv(args.output / 'temporary_replacements.csv', index=False)
    chart(daily, official, args.output / 'nav_comparison.png')
    receipt = {
        'first_local_session': str(start.date()), 'through': str(end.date()), 'stock_manifest_sha256': stock_hash,
        'capital': source, 'benchmark_sha256': digest(args.official),
        'company_event_sha256': None if args.regular_only else digest(args.company_events),
        'comparison_weight_files': [str(path) for path in args.audit_weights],
        'publication_dates': {code: spec[1] for code, spec in INDICES.items()},
        'first_basket_dates': {code: str(day.date()) for code, day in reviews.groupby('index_code')['effective_date'].min().items()},
        'missing_inputs': {'000300': ['2004–2005 full-market prices and eligibility'],
                           **({'930050': ['dated CSI level 2/3 industry, ESG and Connect eligibility']} if signals is None else {})},
    }
    (args.output / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(stats.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
