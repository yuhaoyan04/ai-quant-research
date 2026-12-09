"""Read a frozen development-period instrument and derive its reference-price proxy."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_build.sources import digest
from index_paths import INDEX

DEFAULT_PANEL = INDEX / 'enhancement/data/retrospective-price-panel-20261209-v1'
STAGE = INDEX / 'enhancement/config/research-stage.json'


def development_window(start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if not date(2006, 1, 1) <= first <= last < date(2025, 1, 1):
        raise ValueError('Quote-proxy analysis is restricted to the 2006–2024 development history')
    return first, last


def proxy_moves(rows):
    """First requested observation anchors the interval. Missing comparisons stay missing."""
    rows = rows.sort_values('trade_date').reset_index(drop=True).copy()
    if rows.instrument_id.nunique() > 1 or rows.trade_date.duplicated().any():
        raise ValueError('Expected unique daily records for one instrument')
    valid_mark = rows.mark_close.gt(0) & np.isfinite(rows.mark_close)
    comparable = valid_mark & valid_mark.shift(fill_value=False)
    traded = rows.observed_trade.eq(True)
    quoted = comparable & traded & rows.close.gt(0) & rows.pre_close.gt(0)
    gross = pd.Series(np.nan, index=rows.index, dtype=float)
    gross.loc[quoted] = rows.loc[quoted, 'close'] / rows.loc[quoted, 'pre_close']
    # Hold research units through non-trading sessions; do not invent executions.
    gross.loc[comparable & ~traded] = 1.0
    rows['reference_proxy_return'] = gross - 1
    return rows


def read_development_quotes(instrument, start, end, panel=DEFAULT_PANEL):
    first, last = development_window(start, end)
    active = json.loads(STAGE.read_text())['research_quote_release']
    bundle = INDEX / active['bundle']
    if digest(bundle/'manifest.json') != active['manifest_sha256']:
        raise ValueError('Public research release manifest changed')
    public_files = json.loads((bundle/'manifest.json').read_text())['files']
    if digest(bundle/'summary.json') != public_files['summary.json']:
        raise ValueError('Public research release summary changed')
    summary = json.loads((bundle/'summary.json').read_text())
    if digest(panel/'manifest.json') != summary['panel_manifest_sha256']:
        raise ValueError('Panel does not match the frozen research release')
    receipt = json.loads((panel/'manifest.json').read_text())
    years = {row['year']: row['sha256'] for row in receipt['years']}
    parts = []
    for year in range(first.year, last.year + 1):
        path = panel / f'year={year}/data.parquet'
        if digest(path) != years[year]:
            raise ValueError(f'Frozen partition changed for {year}')
        part = pq.read_table(path, filters=[('instrument_id', '=', instrument),
            ('trade_date', '>=', pd.Timestamp(first)), ('trade_date', '<=', pd.Timestamp(last))],
            columns=receipt['output_columns']).to_pandas()
        parts.append(part)
    return proxy_moves(pd.concat(parts, ignore_index=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instrument', required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--panel', type=Path, default=DEFAULT_PANEL)
    args = parser.parse_args()
    print(read_development_quotes(args.instrument,args.start,args.end,args.panel).to_csv(index=False),end='')
