"""Extract published CSI 500 additions and removals from local review attachments."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import pandas as pd


def read_changes(path):
    if path.suffix in ('.xls', '.xlsx'):
        sheets = pd.read_excel(path, sheet_name=['调出', '调入'], header=None, usecols=[0, 2], dtype=str)
        changes = [rows.loc[rows[0].str.zfill(6).eq('000905'), 2].str.zfill(6).tolist() for rows in sheets.values()]
    else:
        text = subprocess.check_output(['pdftotext', '-layout', str(path), '-'], text=True)
        header = re.search(r'中证\s*500\s*指数\s*(?:样本)?调整名单\s*[：:]?', text)
        if not header:
            raise ValueError(f'Missing CSI 500 adjustment table in {path}')
        body = re.split(r'^\s*(?:沪深|中证)\s*\w+\s*指数\s*(?:样本调整|备选)名单', text[header.end():],
                        flags=re.M, maxsplit=1)[0]
        pairs = [re.findall(r'(?<!\d)\d{6}(?!\d)', line) for line in body.splitlines()]
        changes = list(zip(*(pair for pair in pairs if len(pair) == 2), strict=True))
    removed, added = (set(group) for group in changes)
    if any(len(group) != 50 for group in changes) or len(added) != 50 or len(removed) != 50 or (added & removed):
        raise ValueError(f'Invalid CSI 500 adjustment table in {path}')
    if any(not re.fullmatch(r'\d{6}', code) for code in added | removed):
        raise ValueError(f'Invalid security identifier in {path}')
    return removed, added


def extract(archive):
    root = archive / 'source/regular-rebalances'
    assets = json.loads((root / 'manifest.json').read_text())['source_files']
    coverage = pd.read_csv(archive / 'replication/official_regular_review_coverage.csv', dtype=str)
    coverage = coverage.loc[coverage['index_code'].eq('000852') & coverage['appendix_filename'].notna()]
    output = []
    for row in coverage.itertuples():
        path = root / row.appendix_filename
        source = assets[path.name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError(f'Unexpected archive hash for {path}')
        for direction, stocks in zip(('remove', 'add'), read_changes(path), strict=True):
            for stock in sorted(stocks):
                output.append({'effective_date': row.effective_date, 'announcement_date': row.announcement_date,
                               'action': direction, 'stock_code': stock, 'source_file': path.name,
                               'source_sha256': source['sha256'], 'source_url': source['url']})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default=Path('../Index-Enhance/data/inception/20261125'), type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output file')
    extract(args.archive).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
