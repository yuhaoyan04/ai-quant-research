"""Validate dated trade identities and separate vendor display names from historical states."""

import argparse
import json
from pathlib import Path

import pandas as pd

from index_build.sources import digest


STOCKS = Path('../../A-Share/data/processed/daily_qfq_amount_verified_v1')
NAMES = Path('../../A-Share/data/a_share_full/security_snapshot.parquet')
CODE_CHANGES = Path('config/security_code_links.csv')


def check_identities(rows, changes):
    if rows[['instrument_id', 'security_id', 'trade_date']].isna().any().any():
        raise ValueError('Canonical daily records contain missing identity keys')
    if (rows.duplicated(['instrument_id', 'trade_date']).any()
            or rows.duplicated(['security_id', 'trade_date']).any()):
        raise ValueError('Canonical daily records contain duplicate identity keys')
    expected = rows['instrument_id'].map(changes.set_index('new_instrument_id')['prior_instrument_id'])
    if not rows['security_id'].eq(expected.fillna(rows['instrument_id'])).all():
        raise ValueError('An identity link is missing or absent from the dated exchange mapping')
    for edge in changes.itertuples(index=False):
        old = rows['instrument_id'].eq(edge.prior_instrument_id)
        new = rows['instrument_id'].eq(edge.new_instrument_id)
        before = rows['trade_date'].lt(edge.effective_date)
        if (old & ~before | new & before).any():
            raise ValueError(f'Canonical code falls outside the announced period: {edge.new_instrument_id}')


def audit(stocks, names, code_changes, output):
    manifest = json.loads((stocks / 'manifest.json').read_bytes())
    changes = pd.read_csv(code_changes, parse_dates=['effective_date'])
    names_table = pd.read_parquet(names, columns=['instrument_id', 'asof_date', 'name'])
    names_table = names_table.rename(columns={'asof_date': 'trade_date', 'name': 'vendor_display_name'})
    names_table['trade_date'] = pd.to_datetime(names_table['trade_date'])
    if names_table.duplicated(['instrument_id', 'trade_date']).any():
        raise ValueError('Security display snapshot contains duplicate as-of keys')
    registry_frames, conflicts, compared = [], [], 0
    fields = ['instrument_id', 'security_id', 'trade_date', 'observed_trade', 'is_st']
    for partition in sorted(manifest['partitions']):
        bars = pd.read_parquet(stocks / partition, columns=fields, filters=[
            ('canonical_security_day', '=', True), ('exchange', 'in', ['sh', 'sz'])])
        bars['trade_date'] = pd.to_datetime(bars['trade_date'])
        check_identities(bars, changes)
        observed = bars.loc[bars['observed_trade']]
        daily_registry = observed.groupby(['security_id', 'instrument_id'], as_index=False)['trade_date'].agg(
            first_local_trade='min', last_local_trade='max', observed_sessions='size')
        registry_frames.append(daily_registry)
        year = bars['trade_date'].iat[0].year
        snapshot = names_table.loc[names_table['trade_date'].dt.year.eq(year)]
        matched = observed.loc[observed['is_st'].isin([0, 1])].merge(
            snapshot, on=['instrument_id', 'trade_date'], validate='one_to_one')
        compared += len(matched)
        st_in_name = matched['vendor_display_name'].str.normalize('NFKC').str.match(r'^S?\*?ST', case=False)
        mismatch = st_in_name.ne(matched['is_st'].eq(1))
        conflicts.append(matched.loc[mismatch, [*fields, 'vendor_display_name']].assign(st_in_name=st_in_name[mismatch]))
    registry = pd.concat(registry_frames).groupby(['security_id', 'instrument_id'], as_index=False).agg(
        first_local_trade=('first_local_trade', 'min'), last_local_trade=('last_local_trade', 'max'),
        observed_sessions=('observed_sessions', 'sum'))
    latest = names_table.sort_values('trade_date').drop_duplicates('instrument_id', keep='last')
    registry = registry.merge(latest.rename(columns={'trade_date': 'display_snapshot_date'}),
                              on='instrument_id', how='left', validate='one_to_one')
    mismatches = pd.concat(conflicts, ignore_index=True).sort_values(['trade_date', 'instrument_id'])
    summary = {'stock_manifest_sha256': digest(stocks / 'manifest.json'), 'names_sha256': digest(names),
               'code_changes_sha256': digest(code_changes), 'start': manifest['start_date'], 'through': manifest['end_date'],
               'instruments': len(registry), 'securities': registry['security_id'].nunique(),
               'observed_sessions': int(registry['observed_sessions'].sum()), 'validated_code_changes': len(changes),
               'matched_status_sessions': compared, 'name_flag_disagreements': len(mismatches),
               'securities_with_name_flag_disagreement': mismatches['security_id'].nunique(),
               'status_source': 'daily is_st', 'name_usage': 'latest vendor display only'}
    output.mkdir(parents=True)
    registry.to_csv(output / 'security_registry.csv', index=False)
    mismatches.to_parquet(output / 'name_status_disagreements.parquet', index=False)
    (output / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stocks', type=Path, default=STOCKS)
    parser.add_argument('--names', type=Path, default=NAMES)
    parser.add_argument('--code-changes', type=Path, default=CODE_CHANGES)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.stocks, args.names, args.code_changes, args.output), indent=2))


if __name__ == '__main__':
    main()
