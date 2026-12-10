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


def reference_gross(rows, previous_mark, gap):
    """A valid active-day reference is self-contained. A halt needs a prior holding mark."""
    traded = rows.observed_trade.eq(True)
    mark = rows.mark_close
    reference = rows.pre_close
    has_mark = np.isfinite(mark) & mark.gt(0)
    has_reference = np.isfinite(reference) & reference.gt(0)
    prior = np.isfinite(previous_mark) & previous_mark.gt(0)
    gross = pd.Series(np.nan, index=rows.index, dtype=float)
    active = ~gap & traded & has_mark & has_reference & np.isfinite(rows.close) & rows.close.gt(0)
    gross.loc[active] = rows.loc[active, 'close'] / reference[active]
    # A non-trading ex-date may reset the quote mark. Its own reference determines
    # the adjusted move. An unchanged mark carries, including a code change
    # where the successor symbol reports a stale, unrelated reference.
    halt = ~gap & ~traded & prior & has_mark
    same_mark = halt & mark.eq(previous_mark)
    quoted = halt & ~same_mark & has_reference
    gross.loc[quoted] = mark[quoted] / reference[quoted]
    gross.loc[same_mark] = 1.0
    return gross


def proxy_moves(rows):
    """Compute local, reference-relative moves for a sequence of consecutive sessions."""
    rows = rows.sort_values('trade_date').reset_index(drop=True).copy()
    if rows.instrument_id.nunique() > 1 or rows.trade_date.duplicated().any():
        raise ValueError('Expected unique daily records for one instrument')
    gap = pd.Series(False, index=rows.index)
    rows['reference_proxy_return'] = reference_gross(rows, rows.mark_close.shift(), gap) - 1
    return rows


def read_development_quotes(instrument, start, end, panel=DEFAULT_PANEL, adjusted=None):
    first, last = development_window(start, end)
    stage = json.loads(STAGE.read_text())
    active = stage['research_quote_release']
    bundle = INDEX / active['bundle']
    if digest(bundle/'manifest.json') != active['manifest_sha256']:
        raise ValueError('Public research release manifest changed')
    public_files = json.loads((bundle/'manifest.json').read_text())['files']
    if digest(bundle/'summary.json') != public_files['summary.json']:
        raise ValueError('Public research release summary changed')
    summary = json.loads((bundle/'summary.json').read_text())
    if digest(panel/'manifest.json') != summary['panel_manifest_sha256']:
        raise ValueError('Panel does not match the frozen research release')
    # Read the already chained partitions so the range start has the same
    # treatment as the corresponding row in a full-history request.
    if adjusted is None:
        adjusted = panel.parent / 'causal-adjusted-quotes-20261210-v1'
    binding = stage['adjusted_quote_release']
    evidence = INDEX / binding['bundle']
    if digest(evidence/'manifest.json') != binding['manifest_sha256']:
        raise ValueError('Adjusted quote release evidence changed')
    public_inventory = json.loads((evidence/'manifest.json').read_text())['files']
    public_copy = evidence / 'adjusted_panel_manifest.json'
    pinned = public_inventory[public_copy.name]
    if digest(public_copy) != pinned or digest(adjusted/'manifest.json') != pinned:
        raise ValueError('Adjusted panel does not match the frozen public release')
    manifest = json.loads((adjusted/'manifest.json').read_text())
    if (manifest['protocol'] != 'causal_reference_adjustment_v1'
            or manifest['parent_manifest_sha256'] != summary['panel_manifest_sha256']
            or [r['year'] for r in manifest['years']] != list(range(2006, 2025))):
        raise ValueError('Incompatible development adjustment release')
    years = {row['year']: row['sha256'] for row in manifest['years']}
    parts = []
    for year in range(first.year, last.year + 1):
        path = adjusted / f'year={year}/data.parquet'
        if digest(path) != years[year]:
            raise ValueError(f'Frozen partition changed for {year}')
        part = pq.read_table(path, filters=[('instrument_id', '=', instrument),
            ('trade_date', '>=', pd.Timestamp(first)), ('trade_date', '<=', pd.Timestamp(last))],
            columns=manifest['output_columns']).to_pandas()
        parts.append(part)
    return pd.concat(parts, ignore_index=True).sort_values('trade_date', ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instrument', required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--panel', type=Path, default=DEFAULT_PANEL)
    parser.add_argument('--adjusted', type=Path)
    args = parser.parse_args()
    print(read_development_quotes(args.instrument,args.start,args.end,args.panel,args.adjusted).to_csv(index=False),end='')
