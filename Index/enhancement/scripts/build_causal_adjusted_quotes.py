"""Build the immutable 2006–2024 development-only, reference-price adjustment."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import read_research_quotes as quotes
from index_build.sources import digest

DEFAULT_OUTPUT = quotes.DEFAULT_PANEL.parent / 'causal-adjusted-quotes-20261210-v1'
PARENT_HASH = '7c43cd36d250f5c6088d66506a79b79f2353a7e0de4ced197e5afe507d450e32'
YEARS = range(2006, 2025)


def adjust_year(frame, previous, calendar_offset):
    frame = frame.sort_values(['security_id', 'trade_date'], ignore_index=True).copy()
    keys = frame.security_id
    calendar = pd.Index(frame.trade_date.unique()).sort_values()
    session = pd.Series(calendar.get_indexer(frame.trade_date) + calendar_offset, index=frame.index)
    first = ~keys.duplicated()
    prev = frame.mark_close.groupby(keys, sort=False).shift()
    prev_session = session.groupby(keys, sort=False).shift()
    if not previous.empty:
        prev.loc[first] = keys[first].map(previous.mark_close)
        prev_session.loc[first] = keys[first].map(previous.session).astype(float)
    gap = prev_session.notna() & session.ne(prev_session + 1)
    gross = quotes.reference_gross(frame, prev, gap)
    unknown = gross.isna()
    anchor = prev.isna() | gap | unknown
    old_segment = keys.map(previous.adjustment_segment).astype(float).fillna(0).astype('int32')
    segment = anchor.groupby(keys, sort=False).cumsum().astype('int32') + old_segment
    has_reference = np.isfinite(frame.pre_close) & frame.pre_close.gt(0)
    factor = pd.Series(1.0, index=frame.index)
    link = ~anchor & has_reference & (frame.observed_trade | frame.mark_close.ne(prev))
    factor.loc[link] = prev[link] / frame.pre_close[link]
    carry = first & ~anchor
    factor.loc[carry] *= keys[carry].map(previous.adjustment_scale).astype(float)
    scale = factor.groupby([keys, segment], sort=False).cumprod()
    frame['adjustment_segment'] = segment
    frame['adjustment_scale'] = scale
    frame['reference_proxy_return'] = gross - 1
    frame['adjustment_linked'] = ~anchor
    frame['adjustment_status'] = np.select(
        [gap, prev_session.isna() & unknown, prev_session.isna(), unknown, ~frame.observed_trade],
        ['calendar_gap_anchor', 'first_without_comparison', 'first_with_reference',
         'unknown_comparison_anchor', 'nontrade_valuation'], default='observed_reference')
    for column in ['open', 'high', 'low', 'close']:
        frame[f'adjusted_{column}'] = frame[column].where(frame.execution_eligible) * scale
    frame['adjusted_mark_close'] = frame.mark_close * scale
    # Independent recurrence check, including the previous year's final adjusted mark.
    prev_adjusted = frame.adjusted_mark_close.groupby(keys, sort=False).shift()
    prev_adjusted.loc[first] = keys[first].map(previous.adjusted_mark_close).astype(float)
    linked = ~anchor
    if (not np.isfinite(scale).all() or not scale.gt(0).all() or
            not np.allclose(frame.adjusted_mark_close[linked], prev_adjusted[linked] * gross[linked],
                            rtol=1e-12, atol=1e-12)):
        raise ValueError('Adjustment scale continuity check failed')
    final = ~keys.duplicated(keep='last')
    end = frame.loc[final, ['security_id', 'mark_close', 'adjustment_segment', 'adjustment_scale',
                            'adjusted_mark_close']].set_index('security_id')
    end['session'] = session[final].to_numpy()
    remaining = previous.loc[~previous.index.isin(end.index)]
    if not remaining.empty:
        end = pd.concat([remaining, end])
    return frame, end, len(calendar)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')


def build(panel, output):
    parent = panel / 'manifest.json'
    if digest(parent) != PARENT_HASH:
        raise ValueError('Expected the approved quote-only parent release')
    inventory = {r['year']: r for r in json.loads(parent.read_text())['years']}
    previous = pd.DataFrame(columns=['mark_close', 'session', 'adjustment_scale',
                                     'adjusted_mark_close', 'adjustment_segment'])
    output.mkdir(parents=True, exist_ok=False)
    years, offset = [], 0
    try:
        for year in YEARS:
            name = f'year={year}/data.parquet'
            source = panel / name
            receipt = inventory[year]
            if digest(source) != receipt['sha256']:
                raise ValueError(f'Parent partition changed in {year}')
            frame = pq.ParquetFile(source).read().to_pandas()
            if (len(frame) != receipt['rows'] or not frame.trade_date.dt.year.eq(year).all()
                    or frame.duplicated(['security_id', 'trade_date']).any()):
                raise ValueError(f'Parent key/date reconciliation failed in {year}')
            result, previous, sessions = adjust_year(frame, previous, offset)
            offset += sessions
            if sessions != receipt['sessions']:
                raise ValueError(f'Session reconciliation failed in {year}')
            path = output / name
            path.parent.mkdir()
            result.to_parquet(path, compression='zstd', index=False)
            years.append(dict(year=year, rows=len(result), sessions=sessions,
                              first_date=receipt['first_date'], last_date=receipt['last_date'],
                              parent_sha256=receipt['sha256'], sha256=digest(path),
                              missing_returns=int(result.reference_proxy_return.isna().sum()),
                              status_counts=result.adjustment_status.value_counts().to_dict()))
            print(year, len(result), flush=True)
        summary = dict(rows=sum(y['rows'] for y in years), sessions=offset,
                       first_date=years[0]['first_date'], last_date=years[-1]['last_date'],
                       missing_returns=sum(y['missing_returns'] for y in years),
                       status_counts=pd.DataFrame([y['status_counts'] for y in years]).fillna(0).sum().astype(int).to_dict(),
                       reserved_returns_computed=0, reserved_partitions_opened=0)
        write_json(output / 'summary.json', summary)
        manifest = dict(protocol='causal_reference_adjustment_v1', parent_manifest_sha256=PARENT_HASH,
                        price_basis='Retrospective reference-price proxy in CNY. Each segment starts at its raw mark.',
                        nontrading='An unchanged nontrading mark carries. A changed held mark uses mark_close / pre_close; missing comparisons break the chain.',
                        gap_policy='Start a new segment at the raw mark after missing sessions or unknown comparisons.',
                        account_wealth_certified=False, output_columns=list(result), years=years,
                        summary_sha256=digest(output / 'summary.json'), builder_sha256=digest(Path(__file__)),
                        reference_implementation_sha256=digest(Path(quotes.__file__)))
        write_json(output / '.manifest.tmp', manifest)
        (output / '.manifest.tmp').rename(output / 'manifest.json')
    except Exception:
        shutil.rmtree(output)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=quotes.DEFAULT_PANEL)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.panel, args.output)
