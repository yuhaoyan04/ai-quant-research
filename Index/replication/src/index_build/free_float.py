"""Replay the same rule-built baskets with dated public shareholder deductions."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from index_build.replication import attach_capital, calculate
from index_build.rules_replay import BASES, NEW_BANDS, audit_membership, chart, compare, metrics
from index_build.sources import capital_archive, digest, load_market


MODEL = 'shareholder_bands'
MIXED_CLASS_DISCLOSURES = {'sh.601658', 'sh.601998'}


def normalized_name(name):
    return ''.join(unicodedata.normalize('NFKC', name).split())


def read_equity(cache, symbols):
    equity = {}
    for code in symbols:
        exchange, number = code.split('.')
        file = cache / f'equity-{number}.json'
        report = pd.DataFrame(json.loads(file.read_bytes())['records'])
        if set(report['SECUCODE']) != {f'{number}.{exchange.upper()}'}:
            raise ValueError(f'Wrong security in {file}')
        report = report.rename(columns={'END_DATE': 'effective_date', 'NOTICE_DATE': 'available_date',
                                        'LISTED_A_SHARES': 'unrestricted_a', 'TOTAL_A_SHARES': 'issued_a'})
        for date in ('effective_date', 'available_date'):
            report[date] = pd.to_datetime(report[date], errors='coerce')
        identity = (report['unrestricted_a'] + report['LIMITED_A_SHARES'].fillna(0)).eq(report['issued_a'])
        valid = (identity & report['issued_a'].gt(0) & report['unrestricted_a'].gt(0)
                 & report['effective_date'].notna() & report['available_date'].notna())
        equity[code] = report.loc[valid].sort_values(['effective_date', 'available_date'])
    return equity


def match_groups(rows, rules, *, holder_ids=False):
    groups = pd.Series(pd.NA, index=rows.index, dtype='string')
    for rule in rules.itertuples(index=False):
        found = rows['holder'].str.match(re.compile(rule.name_pattern))
        if groups.loc[found].notna().any():
            raise ValueError(f'Overlapping holder rules for {rule.instrument_id}: {rule.holder_group}')
        groups.loc[found] = rule.holder_group
    if holder_ids and 'HOLDER_CODE' in rows:
        identity = rows['HOLDER_CODE'].astype('string').str.strip()
        identity = identity.where(identity.str.fullmatch(r'[1-9]\d+').fillna(False))
        anchors = groups.dropna().groupby(identity).agg(['first', 'nunique'])
        unambiguous = anchors.loc[anchors['nunique'].eq(1), 'first']
        groups = groups.fillna(identity.map(unambiguous).astype('string'))
    return groups


def reported_control_groups(report):
    # Only a controller explicitly tagged on this report can anchor a new group.
    if 'IS_SJKZR' not in report:
        return report['group']
    groups = report['group'].copy()
    eligible = report['SHARES_TYPE'].eq('A股') & ~report['HOLDER_TYPE'].isin([
        '证券投资基金', 'QFII', '证券账户', '保险产品', '公募基金', '证券公司', '集合理财计划'])
    controller = eligible & report['IS_SJKZR'].eq('1')
    if not controller.any():
        return groups
    groups.loc[controller & groups.isna()] = 'controller:' + report.loc[controller & groups.isna(), 'holder']
    relation = report['CAMRELATION_GROUP_LABEL'].astype('string').str.strip()
    explicit = relation.str.fullmatch(r'一致行动人\([1-9]\d*\)').fillna(False)
    if not (explicit & controller).any():
        return groups
    anchors = groups.loc[explicit & controller].groupby(relation).agg(['first', 'nunique'])
    matched = relation.where(explicit & eligible).map(anchors.loc[anchors['nunique'].eq(1), 'first'])
    return groups.fillna(matched.astype('string'))


def read_disclosures(cache, mapping, equity=None, *, holder_ids=False, use_reported_control=False,
                     identity_audit=None):
    observations = []
    groups = dict(tuple(mapping.groupby('instrument_id', sort=False)))
    codes = equity if use_reported_control else groups
    for code in codes:
        rules = groups.get(code, mapping.iloc[:0])
        exchange, number = code.split('.')
        path = cache / f'holders-{number}.json'
        data = pd.DataFrame(json.loads(path.read_bytes())['records'])
        if set(data['SECUCODE']) != {f'{number}.{exchange.upper()}'}:
            raise ValueError(f'Wrong security in {path}')
        share_classes = ['A股']
        if equity is not None and code in MIXED_CLASS_DISCLOSURES:
            share_classes.append('A股,H股')
        rows = data.loc[data['SHARES_TYPE'].isin(share_classes) & data['IS_REPORT'].eq('1')].copy()
        rows['report_date'] = pd.to_datetime(rows['END_DATE'], errors='coerce')
        notice = pd.to_datetime(rows['NOTICE_DATE'], errors='coerce')
        update = pd.to_datetime(rows['UPDATE_DATE'], errors='coerce')
        rows['available_date'] = notice.mask(update.gt(notice), update)
        rows = rows.loc[notice.notna() & rows['report_date'].lt(rows['available_date']) & rows['HOLD_NUM'].gt(0)]
        rows['holder'] = rows['HOLDER_NAME'].map(normalized_name)
        rows['group'] = match_groups(rows, rules)
        if holder_ids:
            expanded = match_groups(rows, rules, holder_ids=True)
            if identity_audit is not None:
                columns = ['holder', 'HOLDER_CODE', 'report_date', 'available_date', 'HOLD_NUM', 'LISTED_SHARES_RATIO']
                matched = expanded.notna() & rows['group'].isna()
                if matched.any():
                    identity_audit.append(rows.loc[matched, columns].assign(
                        instrument_id=code, holder_group=expanded.loc[matched]))
            rows['group'] = expanded
        for (report_date, available_date), report in rows.groupby(['report_date', 'available_date']):
            if len(report) < 4:
                continue
            precise = report.loc[report['LISTED_SHARES_RATIO'].ge(.5) & report['SHARES_TYPE'].eq('A股')]
            implied = precise['HOLD_NUM'] * 100 / precise['LISTED_SHARES_RATIO']
            issued = implied.median()
            if equity is not None:
                history = equity[code]
                capital = history.loc[history['effective_date'].le(report_date)
                                      & history['available_date'].le(available_date)].tail(1)
                if capital.empty or len(implied) == 0:
                    continue
                issued = capital['issued_a'].iat[0]
                unrestricted = capital['unrestricted_a'].iat[0]
                if not implied.div(unrestricted).between(.997, 1.003).all():
                    continue
            elif len(implied) < 2 or not implied.div(issued).between(.997, 1.003).all():
                continue
            if use_reported_control:
                report = report.assign(group=reported_control_groups(report))
            long_term = report.loc[report['group'].notna()].copy()
            identity = long_term['holder']
            if holder_ids and 'HOLDER_CODE' in long_term:
                ids = long_term['HOLDER_CODE'].astype('string').str.strip()
                identity = ids.where(ids.str.fullmatch(r'[1-9]\d+').fillna(False), identity)
            long_term['identity'] = identity
            long_term = long_term.drop_duplicates(['identity', 'HOLD_NUM'])
            if long_term['identity'].duplicated().any():
                continue
            long_term = long_term.assign(a_shares=long_term['HOLD_NUM'].astype(float))
            if equity is not None:
                mixed = long_term['SHARES_TYPE'].eq('A股,H股')
                a_shares = long_term.loc[mixed, 'LISTED_SHARES_RATIO'] * unrestricted / 100
                usable = a_shares.gt(0) & a_shares.le(long_term.loc[mixed, 'HOLD_NUM'] * 1.00001)
                long_term.loc[mixed, 'a_shares'] = a_shares.where(usable).round()
            quantities = long_term.groupby('group')['a_shares'].sum()
            deducted = quantities.loc[quantities.ge(issued * .05)]
            observations.append({
                'instrument_id': code, 'report_date': report_date, 'available_date': available_date,
                'issued_a_shares': issued, 'strategic_a_shares': deducted.sum(),
                'holder_groups': '|'.join(deducted.index), 'source': path.name,
            })
    return pd.DataFrame(observations).sort_values(['instrument_id', 'report_date', 'available_date'])


def corrected_shares(positions, disclosures, date_column, effective_column, raw_column, banded_column, equity=None):
    keys = positions[['instrument_id', date_column, raw_column]].drop_duplicates()
    selected = []
    for code, reports in disclosures.groupby('instrument_id', sort=False):
        active = keys.loc[keys['instrument_id'].eq(code)]
        for position in active.itertuples(index=False, name=None):
            _, prior, units = position
            known = reports.loc[reports['available_date'].le(prior)].tail(1)
            if known.empty:
                continue
            report = known.iloc[0]
            if report['strategic_a_shares'] <= 0 or prior - report['report_date'] > pd.Timedelta(days=244):
                continue
            issued = report['issued_a_shares']
            capped_units = min(units, issued)
            if equity is not None:
                history = equity[code]
                capital = history.loc[history['effective_date'].le(prior)
                                      & history['available_date'].le(prior)].tail(1)
                if capital.empty:
                    continue
                issued = capital['issued_a'].iat[0]
                if not .9 <= issued / report['issued_a_shares'] <= 1.1:
                    continue
                capped_units = capital['unrestricted_a'].iat[0]
            free = capped_units - report['strategic_a_shares']
            if free <= 0:
                continue
            selected.append({**report.to_dict(), date_column: prior, raw_column: units, 'issued_a_shares': issued,
                             'unrestricted_a_shares': capped_units, 'estimated_free_a_shares': free})
    audit = pd.DataFrame(selected)
    if audit.empty:
        return positions.assign(start_shares=positions[banded_column]), audit
    if audit.duplicated(['instrument_id', date_column, raw_column]).any():
        raise ValueError('Expected unambiguous dated corrections from public disclosures')
    positions = positions.merge(audit.drop(columns=['holder_groups', 'source']),
                                on=['instrument_id', date_column, raw_column], how='left', validate='many_to_one')
    percent = (positions['estimated_free_a_shares'] / positions['issued_a_shares'] * 100).round(8)
    modern_low_band = positions[effective_column].ge(NEW_BANDS) & percent.le(15)
    band = np.where(modern_low_band, np.ceil(percent), np.ceil(percent / 10) * 10)
    band = np.where(percent > 80, 100, band)
    revised = positions['issued_a_shares'] * band / 100
    old_low_band = positions[effective_column].lt(NEW_BANDS) & percent.le(10)
    revised = revised.mask(old_low_band, positions['estimated_free_a_shares'])
    positions['start_shares'] = revised.fillna(positions[banded_column])
    return positions, audit


def paired_metrics(baseline, contender, *, baseline_model='dated_bands', require_same_coverage=True):
    columns = ['index_code', 'trade_date', 'model', *[
        f'{prefix}{basis}_return' for basis in BASES for prefix in ('', 'official_')
    ]]
    left = baseline.loc[baseline['model'].eq(baseline_model), columns]
    panel = left.merge(contender[columns], on=['index_code', 'trade_date'], how='outer', validate='one_to_one',
                       suffixes=('_baseline', '_new'), indicator=True)
    if not panel['_merge'].eq('both').all():
        raise ValueError('Weight-only experiment changed the index calendars')
    summary, segments = [], []
    for code, rows in panel.groupby('index_code', sort=False):
        rows = rows.sort_values('trade_date')
        for basis in BASES:
            before = rows[f'{basis}_return_baseline']
            after = rows[f'{basis}_return_new']
            official = rows[f'official_{basis}_return_baseline']
            np.testing.assert_allclose(official, rows[f'official_{basis}_return_new'], equal_nan=True)
            if require_same_coverage and not before.notna().equals(after.notna()):
                raise ValueError(f'Weight-only experiment changed the observed dates for {code} {basis}')
            returns = pd.DataFrame({'baseline': before, 'new': after, 'official': official})
            valid = returns.notna().all(axis=1)
            groups = (valid & ~valid.shift(fill_value=False)).cumsum().where(valid)
            paired = returns.loc[valid]
            for model in ('baseline', 'new'):
                active = (returns[model] - official).where(valid)
                summary.append({
                    'index_code': code, 'basis': basis, 'model': model, 'paired_days': len(paired),
                    'annual_tracking_error': active.std() * np.sqrt(252),
                    'daily_standard_deviation_bp': active.std() * 1e4, 'daily_mae_bp': active.abs().mean() * 1e4,
                    'max_daily_abs_bp': active.abs().max() * 1e4,
                    'max_rolling_63': active.rolling(63).std().max() * np.sqrt(252),
                    'max_rolling_126': active.rolling(126).std().max() * np.sqrt(252),
                })
            prior = rows['trade_date'].shift()
            for _, block in paired.groupby(groups):
                wealth = (1 + block).prod()
                segments.append({
                    'index_code': code, 'basis': basis, 'anchor': prior.loc[block.index[0]],
                    'end': rows.at[block.index[-1], 'trade_date'], 'days': len(block),
                    'official_return': wealth['official'] - 1,
                    'baseline_return': wealth['baseline'] - 1, 'new_return': wealth['new'] - 1,
                    'baseline_difference_pp': (wealth['baseline'] - wealth['official']) * 100,
                    'new_difference_pp': (wealth['new'] - wealth['official']) * 100,
                    'baseline_relative_wealth': wealth['baseline'] / wealth['official'] - 1,
                    'new_relative_wealth': wealth['new'] / wealth['official'] - 1,
                })
    return pd.DataFrame(summary), pd.DataFrame(segments)


def close_weight_audit(weights, baseline, reference):
    keys = ['index_code', 'trade_date', 'instrument_id']
    reference = reference.loc[reference['index_code'].isin(weights['index_code'])]
    weights = weights.loc[weights['index_code'].isin(reference['index_code'])]
    summary = audit_membership(weights, reference)
    previous = baseline[[*keys, 'replica_weight']].rename(columns={'replica_weight': 'baseline_weight'})
    detail = weights.merge(previous, on=keys, how='outer', validate='one_to_one').merge(
        reference, on=keys, how='outer', validate='one_to_one')
    both = detail['replica_weight'].notna() & detail['normalized_benchmark_weight'].notna()
    detail['abs_gap_shared'] = (detail['replica_weight'] - detail['normalized_benchmark_weight']).abs().where(both, 0)
    detail['omitted_official_weight'] = detail['normalized_benchmark_weight'].where(~both, 0).fillna(0)
    detail['extra_replica_weight'] = detail['replica_weight'].where(~both, 0).fillna(0)
    fields = ['abs_gap_shared', 'omitted_official_weight', 'extra_replica_weight']
    breakdown = detail.groupby(['index_code', 'trade_date'], as_index=False)[fields].sum()
    summary = summary.merge(breakdown, on=['index_code', 'trade_date'], validate='one_to_one')
    return summary, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('reports/rules_replay_v2'))
    parser.add_argument('--stocks', type=Path, default=Path('../../A-Share/data/processed/daily_qfq_amount_verified_v1'))
    parser.add_argument('--capital', type=Path, default=Path('data/benchmark_v1'))
    parser.add_argument('--official', type=Path, default=Path('reports/lifetime_v1/daily_nav.csv'))
    parser.add_argument('--broad-weights', type=Path, default=Path('data/broad_v1/snapshots.parquet'))
    parser.add_argument('--shareholders', type=Path, default=Path('config/free_float_holders.csv'))
    parser.add_argument('--cache', type=Path, default=Path('data/free_float_v1'))
    parser.add_argument('--exact-a-capital', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output directory')

    mapping = pd.read_csv(args.shareholders)
    equity = read_equity(args.cache, mapping['instrument_id'].unique()) if args.exact_a_capital else None
    disclosures = read_disclosures(args.cache, mapping, equity)
    stage = json.loads((args.baseline / 'manifest.json').read_bytes())
    reviews = pd.read_parquet(args.baseline / 'reviews.parquet')
    plans, adjustments = corrected_shares(reviews, disclosures, 'weight_reference_date', 'effective_date',
                                          'raw_float_shares', 'dated_bands_shares', equity)
    plans[MODEL] = plans['start_shares'] * plans['valuation_price']
    plans[MODEL] /= plans.groupby(['index_code', 'effective_date'])[MODEL].transform('sum')
    print(f'{len(disclosures):,} dated disclosures, {plans["strategic_a_shares"].count():,} affected basket rows', flush=True)
    start = pd.Timestamp(stage['first_local_session'])
    end = pd.Timestamp(stage['through'])
    records, source = capital_archive(args.capital)
    market, stock_hash = load_market(args.stocks, start.year, end)
    if stock_hash != stage['stock_manifest_sha256'] or source['sha256'] != stage['capital']['sha256']:
        raise ValueError('Comparable weighting runs require the baseline prices and capital archive')
    market = market.loc[market['exchange'].isin(['sh', 'sz'])]
    sessions = pd.DatetimeIndex(market['trade_date'].unique())
    market = attach_capital(market, records)
    moves = {}
    baseline_moves = {}
    temporary_path = args.baseline / 'temporary_replacements.csv'
    if temporary_path.exists():
        temporary = pd.read_csv(temporary_path, parse_dates=['effective_date'], dtype={'index_code': str})
        baseline_moves = {key: list(group.itertuples(index=False)) for key, group in temporary.assign(
            start_shares=temporary['dated_bands']).groupby(['index_code', 'effective_date'])}
        if temporary['incoming'].isin(disclosures['instrument_id']).any():
            temporary['instrument_id'] = temporary['incoming']
            sessions_prior = pd.Series(sessions[:-1], index=sessions[1:])
            temporary['reference_date'] = temporary['effective_date'].map(sessions_prior)
            temporary, _ = corrected_shares(temporary, disclosures, 'reference_date', 'effective_date',
                                            'raw_float', 'dated_bands', equity)
        else:
            temporary['start_shares'] = temporary['dated_bands']
        moves = {key: list(group.itertuples(index=False)) for key, group in temporary.groupby(
            ['index_code', 'effective_date'])}
    close_date = pd.Timestamp('2026-10-30')
    returns, weights = calculate(market, plans, sessions, sessions[0], end, audit_dates=[close_date], replacements=moves)
    fields = ['index_code', 'trade_date', *[f'official_{basis}_{field}' for basis in BASES for field in ('nav', 'return')]]
    official = pd.read_csv(args.official, usecols=fields, parse_dates=['trade_date'], dtype={'index_code': str})
    official = official.loc[official['trade_date'].le(end)]
    result = compare(returns.assign(model=MODEL), official)
    baseline = pd.read_csv(args.baseline / 'daily.csv', parse_dates=['trade_date'], dtype={'index_code': str})
    paired, segments = paired_metrics(baseline, result)
    args.output.mkdir(parents=True)
    result.to_csv(args.output / 'daily.csv', index=False)
    paired.to_csv(args.output / 'paired_tracking_error.csv', index=False)
    segments.to_csv(args.output / 'continuous_return_differences.csv', index=False)
    metrics(result).to_csv(args.output / 'metrics.csv', index=False)
    plans.to_parquet(args.output / 'reviews.parquet', index=False)
    adjustments.to_csv(args.output / 'disclosure_usage.csv', index=False)
    chart(result.assign(model='dated_bands'), official, args.output / 'nav_comparison.png')
    if weights is not None:
        reference_file = args.capital / 'official_weights_20261030.csv'
        reference = pd.read_csv(reference_file, dtype={'index_code': str}, parse_dates=['trade_date']).rename(
            columns={'official_weight': 'normalized_benchmark_weight'})
        broad = pd.read_parquet(args.broad_weights)
        broad = broad.loc[broad['index_code'].eq('000906') & pd.to_datetime(broad['weight_as_of']).eq(close_date)]
        broad = broad.assign(trade_date=close_date)[reference.columns]
        reference = pd.concat([reference.loc[reference['trade_date'].eq(close_date)], broad])
        previous = reviews.loc[reviews['effective_date'].le(close_date)].copy()
        live_review = previous.groupby('index_code')['effective_date'].transform('max')
        previous = previous.loc[previous['effective_date'].eq(live_review)]
        prior_dates = previous.groupby('index_code')['effective_date'].first()
        active_moves = {key: value for key, value in baseline_moves.items()
                        if key[0] in prior_dates and prior_dates[key[0]] < key[1] <= close_date}
        _, old_weights = calculate(market, previous.assign(start_shares=previous['dated_bands_shares']),
                                   sessions, sessions[0], close_date, audit_dates=[close_date],
                                   replacements=active_moves)
        summary, detail = close_weight_audit(weights, old_weights, reference)
        summary.to_csv(args.output / 'membership_overlap_20261030.csv', index=False)
        detail.to_csv(args.output / 'weight_comparison_20261030.csv', index=False)
    receipt = {
        'baseline': str(args.baseline), 'through': str(end.date()), 'stock_manifest_sha256': stock_hash,
        'holders_mapping_sha256': digest(args.shareholders),
        'capital_files_sha256': {code: digest(args.cache / f'equity-{code.split(".")[1]}.json')
                                 for code in equity} if equity is not None else {},
        'disclosure_files_sha256': {code: digest(args.cache / f'holders-{code.split(".")[1]}.json')
                                    for code in mapping['instrument_id'].unique()},
    }
    (args.output / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(paired.loc[paired['basis'].eq('total')].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
