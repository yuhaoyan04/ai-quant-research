"""Normalize date-stamped public data for the four broad-index experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd


COUNTS = {'000300': 300, '000905': 500, '000906': 800, '930050': 50}
TOTAL = {'000300': 'H00300', '000905': 'H00905', '000906': 'H00906', '930050': '930050CNY010'}
ALIASES = {'sz.300114': ('sz.302132', '2025-02-17')}


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instrument(raw):
    code = str(raw).split('.')[0].zfill(6)
    if not re.fullmatch(r'[036]\d{5}', code):
        raise ValueError(f'Invalid A-share identifier {raw}')
    return ('sh.' if code.startswith('6') else 'sz.') + code


def dated_code(code, date):
    for old, (new, effective) in ALIASES.items():
        if code in (old, new):
            return new if date >= effective else old
    return code


def csv_snapshot(data, code, date, source, units=100.):
    return pd.DataFrame(data, columns=['instrument_id', 'raw_weight']).assign(
        index_code=code, weight_as_of=date, source=source, raw_weight=lambda rows: rows['raw_weight'].astype(float) / units,
    )


def gather_snapshots(cache, archive, original):
    paths = [archive / 'complete_weight_snapshots.parquet', original / 'official_weights_20261030.csv']
    csi300 = pd.read_parquet(paths[0], filters=[('index_code', '=', '000300'), ('weight_as_of', '>=', '2023-12-01')])
    frames = [csi300[['index_code', 'weight_as_of', 'source', 'instrument_id', 'normalized_benchmark_weight']]
              .rename(columns={'normalized_benchmark_weight': 'raw_weight'}).assign(source='Local CSI300 archive')]
    official = pd.read_csv(paths[1], dtype={'index_code': str})
    official = official.loc[official['index_code'].isin(COUNTS)].rename(columns={'trade_date': 'weight_as_of', 'official_weight': 'raw_weight'})
    frames.append(official.assign(source='CSI official close file'))
    for code in COUNTS:
        ft = cache / f'ft-{code}.json'
        paths.append(ft)
        result = json.loads(ft.read_bytes())['data']['index_weights'][0]
        if result['index_code'] != code:
            raise ValueError(f'FT index code differs in {ft}')
        for period in result['periods']:
            data = [(instrument(row['component_code']), row['weight']) for row in period['components']]
            frames.append(csv_snapshot(data, code, period['date'], 'FTShare close archive'))
        for path in sorted(cache.glob(f'dolt-{code}-*.json')):
            paths.append(path)
            for row in json.loads(path.read_bytes())['rows']:
                data = [(instrument(symbol), value) for symbol, value in json.loads(row['data'])]
                if len(data) != int(row['n']):
                    raise ValueError(f'Incomplete SQL response from {path}')
                frames.append(csv_snapshot(data, code, row['trade_date'], 'DoltHub close archive'))
        workbook = cache / f'official-{code}.xls'
        if workbook.is_file():
            paths.append(workbook)
            table = pd.read_excel(workbook, dtype=str)
            if set(table['指数代码 Index Code']) != {code}:
                raise ValueError(f'Unexpected CSI index in {workbook}')
            for date, rows in table.groupby('日期Date'):
                weight = [(instrument(symbol), w) for symbol, w in zip(rows['成份券代码Constituent Code'], rows['权重(%)weight'], strict=True)]
                frames.append(csv_snapshot(weight, code, pd.Timestamp(date).strftime('%Y-%m-%d'), 'CSI official close file'))
    return pd.concat(frames, ignore_index=True), paths


def validate_snapshots(snapshots):
    priority = {'CSI official close file': 0, 'FTShare close archive': 1, 'Local CSI300 archive': 2, 'DoltHub close archive': 3}
    keys = ['index_code', 'weight_as_of', 'source']
    accepted, checks = [], []
    for (code, date, source), frame in snapshots.groupby(keys):
        frame = frame.copy()
        raw_codes = frame['instrument_id']
        frame['instrument_id'] = raw_codes.map(lambda value: dated_code(value, date))
        duplicates = frame.loc[frame['instrument_id'].duplicated(keep=False)]
        consistent = duplicates.groupby('instrument_id')['raw_weight'].nunique().le(1).all()
        frame = frame.drop_duplicates('instrument_id')
        mass = frame['raw_weight'].sum()
        valid = consistent and len(frame) == COUNTS[code] and frame['raw_weight'].gt(0).all() and abs(mass - 1) <= .005
        checks.append(dict(zip(keys, (code, date, source), strict=True)) | {'raw_rows': len(raw_codes),
                           'unique_rows': len(frame), 'raw_weight_sum': mass, 'passes_validation': valid})
        if valid:
            accepted.append(frame.assign(normalized_benchmark_weight=frame['raw_weight'] / mass))
    frame = pd.concat(accepted, ignore_index=True)
    winner = frame[keys].drop_duplicates().sort_values('source', key=lambda column: column.map(priority))
    winner = winner.drop_duplicates(keys[:2])
    selected = frame.merge(winner, on=keys, validate='many_to_one')
    return selected, pd.DataFrame(checks).merge(winner.assign(selected=True), on=keys, how='left')


def read_changes(archive, original, first, end):
    path = archive / 'replication/official_regular_review_changes.csv'
    a300 = pd.read_csv(path, dtype=str).query('index_code == "000300"')
    a300['source'] = 'CSI notice ' + a300['notice_id']
    auxiliary = original / 'csi500_published_changes_20151214_20260615.csv'
    a500 = pd.read_csv(auxiliary, dtype=str).assign(index_code='000905')
    a500['instrument_id'] = a500['stock_code'].map(instrument)
    a500['source'] = 'CSI attachment ' + a500['source_file']
    keys = ['index_code', 'effective_date', 'action', 'instrument_id', 'source']
    changes = pd.concat([a300[keys], a500[keys]], ignore_index=True)
    paths = [path, auxiliary]
    for day, notice in {'2024-12-16': '15471', '2025-06-16': '15690', '2025-12-15': '3006000', '2026-06-15': '3006137'}.items():
        path = archive / 'source/regular-rebalances' / f'{notice}.pdf'
        paths.append(path)
        text = subprocess.check_output(['pdftotext', '-layout', str(path), '-'], text=True)
        body = re.split(r'中证\s*A50\s*指数样本调整名单[：:]', text, maxsplit=1)[1]
        body = re.split(r'中证\s*A100\s*指数样本调整名单[：:]', body, maxsplit=1)[0]
        numbers = [re.findall(r'(?<!\d)\d{6}(?!\d)', line) for line in body.splitlines()]
        pairs = [pair for pair in numbers if len(pair) == 2]
        if not 1 <= len(pairs) <= COUNTS['930050']:
            raise ValueError(f'Unrecognized CSI A50 changes in {path}')
        rows = [('930050', day, action, instrument(symbol), f'CSI attachment {notice}')
                for pair in pairs for action, symbol in zip(('remove', 'add'), pair, strict=True)]
        changes = pd.concat([changes, pd.DataFrame(rows, columns=keys)], ignore_index=True)
    changes = changes.loc[changes['effective_date'].between(first, end)].copy()
    changes['instrument_id'] = [dated_code(code, day) for code, day in zip(changes['instrument_id'], changes['effective_date'], strict=True)]
    for day, group in changes.loc[changes['index_code'].isin(['000300', '000905'])].groupby('effective_date'):
        if group['index_code'].nunique() != 2:
            continue
        out = set(group.loc[group['action'].eq('remove'), 'instrument_id'])
        add = set(group.loc[group['action'].eq('add'), 'instrument_id'])
        rows = [('000906', day, action, item, 'CSI300 and CSI500 notices')
                for action, items in (('remove', out - add), ('add', add - out)) for item in sorted(items)]
        changes = pd.concat([changes, pd.DataFrame(rows, columns=keys)], ignore_index=True)
    return changes, paths


def read_temporary(cache, archive, snapshots):
    events, paths = [], []
    for day, number, exchange in [
        ('2025-03-04', '15546', 'https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250226_10773005.shtml'),
        ('2025-09-05', '1006022', 'https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250829_10790128.shtml'),
    ]:
        file = cache / f'notice-{number}.xlsx'
        receipt = archive / 'source/rebalance-event-audit' / f'{number}.json'
        paths.extend([file, receipt])
        body = pd.read_excel(file, dtype=str)
        link = json.loads(receipt.read_bytes())['data']['enclosureList'][0]['fileUrl']
        for code, outgoing, incoming in body.loc[body['指数代码'].isin(COUNTS), ['指数代码', '调出', '调入']].itertuples(index=False, name=None):
            events.append((code, day, instrument(outgoing), instrument(incoming), link, exchange, 'CSI notice plus exchange effective date'))

    for code in ('000300', '000905', '000906'):
        dates = ['2026-09-30'] + (['2026-10-12'] if code != '000300' else []) + ['2026-10-19']
        before, day = dates[-2:]
        weights = snapshots.loc[snapshots['index_code'].eq(code)]
        old = set(weights.loc[weights['weight_as_of'].eq(before), 'instrument_id'])
        new = set(weights.loc[weights['weight_as_of'].eq(day), 'instrument_id'])
        removed, added = old - new, new - old
        if len(removed) != len(added) or not removed <= {'sh.601059', 'sh.601198'} or not removed:
            raise ValueError(f'October archived membership differs for {code}')
        # Only the outgoing and incoming sets matter for simultaneous index changes.
        for excluded, entrant in zip(sorted(removed), sorted(added), strict=True):
            events.append((code, day, excluded, entrant, 'https://market.ft.tech/gateway/api/v1/market/data/index/index_weight_summary?index_code=' + code,
                           'https://www.sse.com.cn/assortment/stock/list/info/announcement/index.shtml?productId=' + excluded[-6:],
                           'dated before/after snapshots and exchange delisting'))
    columns = ['index_code', 'effective_date', 'outgoing', 'incoming', 'source_url', 'exchange_url', 'evidence']
    return pd.DataFrame(events, columns=columns).assign(terminal_price=np.nan), paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/broad_v1'))
    parser.add_argument('--archive', type=Path, default=Path('../Index-Enhance/data/inception/20261125'))
    parser.add_argument('--original', type=Path, default=Path('data/benchmark_v1'))
    args = parser.parse_args()
    raw, paths = gather_snapshots(args.cache, args.archive, args.original)
    weights, audit = validate_snapshots(raw)
    changes, review_paths = read_changes(args.archive, args.original, weights['weight_as_of'].min(), '2026-11-25')
    temporary, temporary_paths = read_temporary(args.cache, args.archive, weights)
    weights.to_parquet(args.cache / 'snapshots.parquet', index=False)
    audit.to_csv(args.cache / 'snapshot_audit.csv', index=False)
    changes.to_csv(args.cache / 'regular_changes.csv', index=False)
    temporary.to_csv(args.cache / 'temporary_changes.csv', index=False)
    all_paths = paths + review_paths + temporary_paths
    hashes = {str(f): hash_file(f) for f in all_paths}
    (args.cache / 'input_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(weights.groupby('index_code')['weight_as_of'].agg(['min', 'max', 'nunique']).to_string())


if __name__ == '__main__':
    main()
