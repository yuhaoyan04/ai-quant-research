"""Rebuild the four baskets from historical stock data and public rules."""

import calendar
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    label: str
    count: int
    liquidity: float
    incumbent_liquidity: float
    new_rank: int
    incumbent_rank: int


RULES = {
    '000300': Rule('CSI 300', 300, .50, .60, 240, 360),
    '000905': Rule('CSI 500', 500, .80, .90, 400, 600),
    '000852': Rule('CSI 1000', 1000, .80, .90, 800, 1200),
    '399006': Rule('ChiNext', 100, .90, .90, 70, 130),
}


def attach_capital(market, records):
    fields = dict(zip(records.columns[-4:], ('v1', 'v2', 'v3', 'v4'), strict=True))
    records = records.rename(columns=fields).copy()
    prefix = records['market'].map({0: 'sz.', 1: 'sh.', 2: 'bj.'})
    records['instrument_id'] = prefix + records['code']
    records['trade_date'] = pd.to_datetime(records['datetime'].astype(str), format='%Y%m%d', errors='coerce')
    records = records.dropna(subset=['instrument_id', 'trade_date'])
    keys = ['trade_date', 'instrument_id']
    changes = records.loc[records['category'].isin([2, 3, 4, 5, 7, 8, 9, 10]) & records['v4'].gt(0)].copy()
    # On dates with repeated records, keep the terminal capital structure in source order.
    changes = changes.drop_duplicates(keys, keep='last').sort_values(keys)
    changes['total_shares'] = changes['v4'] * 10_000
    changes['circulating_shares'] = changes['v3'].where(changes['v3'].gt(0)) * 10_000
    market = pd.merge_asof(market, changes[[*keys, 'total_shares', 'circulating_shares']],
                           on='trade_date', by='instrument_id', direction='backward')
    for column in ('total_shares', 'circulating_shares'):
        market[column] = market.groupby('security_id', sort=False)[column].ffill()
    market['circulating_shares'] = market['circulating_shares'].fillna(market['float_shares_est'])
    market['circulating_shares'] = market['circulating_shares'].clip(upper=market['total_shares'])

    actions = records.loc[records['category'].eq(1), [*keys, 'v1', 'v2', 'v3', 'v4']].drop_duplicates()
    actions = actions.loc[actions['v1'].ge(0) & actions['v3'].ge(0) & actions['v4'].ge(0)]
    actions['cash'] = actions['v1'] / 10
    actions['bonus'] = actions['v3'] / 10
    actions['rights'] = actions['v4'] / 10
    actions['rights_proceeds'] = actions['rights'] * actions['v2']
    actions = actions.groupby(keys, as_index=False)[['cash', 'bonus', 'rights', 'rights_proceeds']].sum()
    market = market.merge(actions, on=keys, how='left', validate='one_to_one', sort=False)
    market['quote'] = market['close'].where(market['observed_trade'] & market['close'].gt(0))
    market['mark'] = market.groupby('security_id', sort=False)['quote'].ffill()
    market['size'] = market['mark'] * market['total_shares']
    market['daily_amount'] = market['amount'].where(market['observed_trade']).mask(market['trade_status'].eq(0), 0)
    market['observed_sessions'] = market.groupby('security_id', sort=False)['observed_trade'].cumsum()
    return market


def review_dates(sessions, start, end):
    reviews = []
    for year in range(start.year - 1, end.year + 1):
        for cutoff_month, review_month in ((4, 6), (10, 12)):
            cutoff = pd.Timestamp(year, cutoff_month, calendar.monthrange(year, cutoff_month)[1])
            first = pd.Timestamp(year, review_month, 1)
            second_friday = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 7)
            position = sessions.searchsorted(second_friday, side='right')
            # A partial final month can contain no trading day after the scheduled Friday.
            if 0 < position < len(sessions) and sessions[position] <= end and sessions[position] - second_friday <= pd.Timedelta(days=10):
                reviews.append((cutoff, sessions[position - 1], sessions[position]))
    first_review = max(i for i, (_, _, day) in enumerate(reviews) if day <= start)
    return reviews[max(first_review - 1, 0):]


def review_universe(market, first_trade, cutoff, decision, months, *, require_size=True):
    beginning = cutoff + pd.Timedelta(days=1) - pd.DateOffset(months=months)
    history = market.loc[market['trade_date'].between(beginning, cutoff) & market['available_date'].le(decision)]
    if months == 12:
        history = history.loc[history['observed_sessions'].ge(6)]
    grouped = history.groupby('security_id', sort=False)
    ranking = grouped.agg(avg_size=('size', 'mean'), avg_amount=('daily_amount', 'mean'),
                          size_observations=('size', 'count'), last_date=('trade_date', 'max'))
    latest = grouped.tail(1).set_index('security_id')
    ranking = ranking.join(latest[['instrument_id', 'exchange', 'is_st', 'circulating_shares', 'total_shares']])
    ranking['first_trade'] = first_trade
    available = ranking['avg_amount'].gt(0) & ranking['last_date'].ge(cutoff - pd.Timedelta(days=35))
    if require_size:
        available &= ranking['size_observations'].ge(5) & ranking['avg_size'].gt(0)
    ranking = ranking.loc[available]
    ranking['growth'] = ranking['instrument_id'].str.startswith('sz.30')
    ranking['star'] = ranking['instrument_id'].str.startswith(('sh.688', 'sh.689'))
    return ranking.sort_index().sort_values('avg_size', ascending=False, kind='stable')


def eligible(ranking, code, cutoff):
    if code == '399006':
        shenzhen = ranking.loc[ranking['exchange'].eq('sz')]
        large = shenzhen.head(ceil(len(shenzhen) * .01)).index
        old_enough = ranking['first_trade'].lt(cutoff - pd.DateOffset(months=6)) | ranking.index.isin(large)
        allowed = ranking['growth'] & old_enough
    else:
        beijing = ranking['exchange'].eq('bj')
        growth_and_star = ranking['star'] | (ranking['growth'] & (code != '000852'))
        young_exception = ranking.index.isin(ranking.loc[~beijing].head(30).index)
        regular = ranking['first_trade'].lt(cutoff - pd.DateOffset(months=3)) | young_exception
        allowed = regular.mask(growth_and_star, ranking['first_trade'].lt(cutoff - pd.DateOffset(years=1)))
        allowed = allowed.mask(beijing, (code == '000852') & ranking['first_trade'].lt(cutoff - pd.DateOffset(years=2)))
    return ranking.loc[allowed & ranking['is_st'].eq(0) & ranking['circulating_shares'].gt(0)]


def select(ranking, rule, incumbents):
    by_amount = ranking.sort_values('avg_amount', ascending=False, kind='stable')
    old = by_amount.index.isin(incumbents)
    rank = np.arange(1, len(by_amount) + 1)
    cutoff = np.where(old, rule.incumbent_liquidity, rule.liquidity) * len(by_amount)
    ordered = ranking.loc[ranking.index.isin(by_amount.index[rank <= np.floor(cutoff)])]
    if len(ordered) < rule.count:
        raise ValueError(f'{rule.label}: {len(ordered)} eligible securities for {rule.count} places')
    if not len(incumbents):
        return ordered.iloc[:rule.count]

    rank = np.arange(1, len(ordered) + 1)
    old = ordered.index.isin(incumbents)
    priority = np.where(old, rank <= rule.incumbent_rank, rank <= rule.new_rank)
    selected = ordered.index[priority].append(ordered.index[~priority])[:rule.count]
    remaining_old = ordered.index[old].difference(selected, sort=False)
    changes = len(selected.difference(incumbents))
    swaps = min(max(0, changes - rule.count // 10), len(remaining_old))
    if swaps:
        weakest_new = ordered.index[ordered.index.isin(selected.difference(incumbents))][-swaps:]
        selected = selected.difference(weakest_new, sort=False).append(remaining_old[:swaps])
    return ordered.loc[ordered.index.isin(selected)]


def banded_shares(circulating, total):
    ratio = np.minimum(circulating / total, 1)
    percent = np.round(ratio * 100, 8)
    band = np.where(percent <= 15, np.ceil(percent), np.ceil(percent / 10) * 10)
    band = np.where(percent > 80, 100, band)
    return total * band / 100


def cap_weights(values, cap):
    weights = values / values.sum()
    if cap is None:
        return weights
    capped = weights.gt(cap)
    while capped.any():
        weights.loc[capped] = cap
        free = weights.lt(cap)
        if not free.any():
            break
        weights.loc[free] *= (1 - cap * (~free).sum()) / weights.loc[free].sum()
        capped = weights.gt(cap + 1e-12)
    if not np.isclose(weights.sum(), 1) or weights.max() > cap + 1e-12:
        raise ValueError('Weight cap cannot be satisfied')
    return weights


def build_reviews(market, sessions, start, end):
    first_trade = market.loc[market['observed_trade']].groupby('security_id')['trade_date'].min()
    previous = {code: pd.Index([]) for code in RULES}
    output = []
    days = market.set_index('trade_date', drop=False)
    for cutoff, prior, effective in review_dates(sessions, start, end):
        prior_close = days.loc[prior].set_index('security_id')
        annual = review_universe(market, first_trade, cutoff, prior, 12)
        semiannual = review_universe(market, first_trade, cutoff, prior, 6)
        print(f'Review {effective.date()}: {len(annual):,} ranked A-shares', flush=True)
        for code, rule in RULES.items():
            candidate = eligible(semiannual if code == '399006' else annual, code, cutoff)
            capital = prior_close.reindex(candidate.index)[['mark', 'total_shares', 'circulating_shares']]
            candidate = candidate.loc[capital.gt(0).all(axis=1)]
            largest = candidate.index[:300]
            if code == '000905':
                candidate = candidate.drop(index=previous['000300'].union(largest), errors='ignore')
            if code == '000852':
                excluded = previous['000300'].union(previous['000905']).union(largest)
                candidate = candidate.drop(index=excluded, errors='ignore')
            chosen = select(candidate, rule, previous[code])
            weight_inputs = capital.loc[chosen.index]
            shares = weight_inputs['circulating_shares']
            cap = None
            if code != '399006':
                shares = banded_shares(shares, weight_inputs['total_shares'])
            elif effective >= pd.Timestamp('2025-06-16'):
                cap = .20
            weights = cap_weights(shares * weight_inputs['mark'], cap)
            output.append(pd.DataFrame({
                'index_code': code, 'cutoff_date': cutoff, 'weight_reference_date': prior, 'effective_date': effective,
                'instrument_id': prior_close.loc[chosen.index, 'instrument_id'], 'avg_total_cap_proxy': chosen['avg_size'],
                'avg_amount': chosen['avg_amount'], 'start_weight': weights, 'start_shares': weights / weight_inputs['mark'],
                'incumbent': chosen.index.isin(previous[code]),
            }).reset_index())
            previous[code] = chosen.index
    return pd.concat(output, ignore_index=True)


def daily_valuation(quotes, previous):
    traded = quotes['observed_trade'].eq(True)
    reference = quotes['pre_close'].where(quotes['return_reference_consistent'].eq(True) & traded)
    total_basis = reference.fillna(previous)
    actions = quotes[['cash', 'bonus', 'rights', 'rights_proceeds']].fillna(0)
    cash, bonus, rights, rights_proceeds = actions.to_numpy().T
    ratio = 1 + bonus + rights
    action_seen = (cash > 0) | (ratio != 1)
    expected = (previous - cash + rights_proceeds) / ratio
    # Pure cash distributions can differ slightly per registered share because treasury shares are excluded.
    tolerance = np.where((cash > 0) & (ratio == 1), np.maximum(.011, cash * .02), .011)
    valid_action = action_seen & np.isclose(reference, expected, rtol=0, atol=tolerance)
    price_basis = total_basis.where(~valid_action, (previous + rights_proceeds) / ratio)
    quote = quotes['quote'].fillna(previous)
    suspended = quotes['trade_status'].eq(0) & ~traded
    missing = (~traded & ~suspended) | (traded & reference.isna())
    ambiguous = (reference - previous).abs().gt(.011) & ~valid_action
    return quote, price_basis, total_basis, np.where(valid_action, ratio, 1), suspended, missing, ambiguous


def calculate(market, reviews, sessions, anchor, end, audit_date=None, *, audit_dates=None, gap_audit=None,
              replacements=None, exit_audit=None):
    first_effective = reviews['effective_date'].min()
    daily = market.loc[market['trade_date'].between(first_effective - pd.Timedelta(days=10), end)]
    eligible_ids = pd.Index(reviews['security_id'].unique())
    if replacements is not None:
        eligible_ids = eligible_ids.union([row.incoming for changes in replacements.values() for row in changes])
    day_groups = {day: group.set_index('security_id') for day, group in
                  daily.loc[daily['security_id'].isin(eligible_ids)].groupby('trade_date', sort=False)}
    book = {}
    rows, audited_weights = [], []
    audit_days = set(audit_dates) if audit_dates is not None else {audit_date}
    change = {day: frame for day, frame in reviews.groupby('effective_date', sort=False)}
    for day in sessions[(sessions >= first_effective) & (sessions <= end)]:
        quotes = day_groups[day]
        if day in change:
            for code, frame in change[day].groupby('index_code', sort=False):
                holdings = frame.set_index('security_id')['start_shares']
                prior = frame['weight_reference_date'].iloc[0]
                prior_marks = day_groups[prior]['mark'].reindex(holdings.index)
                book[code] = holdings, prior_marks
        for code, (shares, mark) in book.items():
            exit_factor = 1.
            moves = replacements.get((code, day)) if replacements is not None else None
            if moves:
                opening_value = shares.dot(mark)
                shares, mark = shares.copy(), mark.copy()
                for move in moves:
                    outgoing_price = mark.pop(move.outgoing)
                    outgoing_shares = shares.pop(move.outgoing)
                    price = outgoing_price
                    if pd.notna(move.terminal_price):
                        price = move.terminal_price
                    contribution = outgoing_shares * (price - outgoing_price) / opening_value
                    exit_factor += contribution
                    if exit_audit is not None:
                        exit_audit.append({'trade_date': day, 'index_code': code, 'outgoing': move.outgoing,
                                           'incoming': move.incoming, 'previous_mark': outgoing_price,
                                           'exit_mark': price, 'old_weight': outgoing_shares * outgoing_price / opening_value,
                                           'terminal_return_contribution': contribution})
                    shares.loc[move.incoming] = move.start_shares
                    mark.loc[move.incoming] = move.reference_price
            current = quotes.reindex(shares.index)
            quote, price_basis, total_basis, multiplier, suspended, missing, ambiguous = daily_valuation(current, mark)
            shares = shares * multiplier
            market_value = shares.dot(quote)
            price_base = shares.dot(price_basis)
            total_base = shares.dot(total_basis)
            if not np.isfinite([market_value, price_base, total_base]).all() or min(market_value, price_base, total_base) <= 0:
                raise ValueError(f'Unpriced basket on {day.date()} for {code}')
            if day > anchor:
                weights = shares * total_basis / total_base
                rows.append((day, code, exit_factor * market_value / price_base - 1,
                             exit_factor * market_value / total_base - 1,
                             weights.loc[suspended].sum(), weights.loc[missing].sum(), weights.loc[ambiguous].sum()))
                if gap_audit is not None and (missing | ambiguous).any():
                    affected = (missing | ambiguous)
                    symbols = current['instrument_id'].fillna(pd.Series(shares.index, index=shares.index))
                    gap_audit.append(pd.DataFrame({
                        'trade_date': day, 'index_code': code, 'instrument_id': symbols.loc[affected],
                        'missing_quote_or_reference': missing.loc[affected],
                        'unclassified_corporate_action': ambiguous.loc[affected],
                        'weight': weights.loc[affected],
                    }).rename_axis('security_id').reset_index())
            if day in audit_days:
                symbols = current['instrument_id'].fillna(pd.Series(shares.index, index=shares.index))
                weights = pd.DataFrame({'index_code': code, 'instrument_id': symbols,
                                        'replica_weight': shares * quote / market_value})
                if audit_dates is not None:
                    weights['trade_date'] = day
                    weights['security_id'] = weights.index
                audited_weights.append(weights)
            book[code] = shares, quote
    returns = pd.DataFrame(rows, columns=['trade_date', 'index_code', 'price_return', 'total_return',
                                          'suspended_weight', 'missing_weight', 'unclassified_action_weight'])
    snapshot = pd.concat(audited_weights, ignore_index=True) if audited_weights else None
    return returns, snapshot
