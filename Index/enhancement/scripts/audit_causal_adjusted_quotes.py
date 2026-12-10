"""Independently reconcile development adjustments to frozen quotes and identity evidence."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_build.sources import digest
from index_paths import ENHANCEMENT

DATA = ENHANCEMENT / 'data'
PARENT = DATA / 'retrospective-price-panel-20261209-v1'
ADJUSTED = DATA / 'causal-adjusted-quotes-20261210-v1'
IDENTITY = DATA / 'full-history-candidate-20261209-v21/identity_proofs'
RECEIPT = ENHANCEMENT / 'analysis/causal-adjusted-quotes-20261210-v1/audit.json'


def verify_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Hash mismatch at {path}')


def same_numeric(actual, expected, name):
    if not np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                       equal_nan=True, rtol=2e-12, atol=1e-12):
        raise ValueError(f'Adjustment reconciliation failed for {name}')


def verify(panel=PARENT, adjusted=ADJUSTED):
    verify_hash(panel/'manifest.json', '7c43cd36d250f5c6088d66506a79b79f2353a7e0de4ced197e5afe507d450e32')
    src = json.loads((panel/'manifest.json').read_text())
    manifest = json.loads((adjusted/'manifest.json').read_text())
    actual_years = [row['year'] for row in manifest['years']]
    if actual_years != list(range(2006, 2025)) or manifest['parent_manifest_sha256'] != digest(panel/'manifest.json'):
        raise ValueError('Unexpected parent or year range')
    verify_hash(adjusted/'summary.json', manifest['summary_sha256'])
    verify_hash(IDENTITY/'manifest.json', '4d106f7beef803495b14fd6312ec264e24c45d050a1ad68df0a7234244b01f20')
    evidence = json.loads((IDENTITY/'manifest.json').read_text())['files']
    for name, hash_value in evidence.items():
        verify_hash(IDENTITY/name, hash_value)
    links = pd.read_csv(IDENTITY/'verified_links.csv')
    expected_switches = set()
    for row in links.itertuples():
        if row.primary_code_change_verified is not True or row.pdf_sha256 not in evidence.values():
            raise ValueError('Invalid issuer evidence')
        expected_switches.add((row.prior_instrument_id,row.new_instrument_id,row.effective_date))
    audits, actual_switches = [], set()
    tail = pd.DataFrame(columns=['mark_close','adjusted_mark_close','instrument_id','trade_date','adjustment_segment'])
    prior_session = None
    for year, record in zip(actual_years, manifest['years']):
        name = f'year={year}/data.parquet'
        parent_record = next(x for x in src['years'] if x['year'] == year)
        verify_hash(panel/name, parent_record['sha256'])
        if parent_record['sha256'] != record['parent_sha256']:
            raise ValueError('Parent partition mismatch')
        verify_hash(adjusted/name, record['sha256'])
        parent = pq.ParquetFile(panel/name).read().to_pandas().sort_values(['security_id','trade_date'],ignore_index=True)
        frame = pq.ParquetFile(adjusted/name).read().to_pandas().sort_values(['security_id','trade_date'],ignore_index=True)
        pd.testing.assert_frame_equal(parent, frame[parent.columns], check_exact=True)
        del parent
        if frame.duplicated(['security_id','trade_date']).any():
            raise ValueError('Duplicate security-day key')
        dates = pd.Index(sorted(frame.trade_date.unique()))
        predecessor = pd.Series([prior_session, *dates[:-1]], index=dates, dtype='datetime64[ns]')
        prior_session = dates[-1]
        groups = frame.groupby('security_id', sort=False)
        prev = groups[list(tail.columns)].shift()
        first = ~frame.security_id.duplicated()
        for column in tail:
            if not tail.empty:
                prev.loc[first, column] = frame.loc[first,'security_id'].map(tail[column]).to_numpy()
        have_prior = prev.trade_date.notna()
        contiguous = have_prior & prev.trade_date.eq(frame.trade_date.map(predecessor))
        is_gap = have_prior & ~contiguous
        traded = frame.observed_trade
        same_halt_mark = ~traded & contiguous & frame.mark_close.eq(prev.mark_close)
        has_ref = np.isfinite(frame.pre_close) & frame.pre_close.gt(0)
        move = pd.Series(np.nan, index=frame.index)
        active = traded & ~is_gap & has_ref
        move.loc[active] = frame.close[active] / frame.pre_close[active] - 1
        marked = ~traded & contiguous & ~same_halt_mark & has_ref
        move.loc[marked] = frame.mark_close[marked] / frame.pre_close[marked] - 1
        move.loc[same_halt_mark] = 0.
        same_numeric(frame.reference_proxy_return,move,'daily return')
        linked = contiguous & move.notna()
        if not frame.adjustment_linked.eq(linked).all():
            raise ValueError('Broken or spurious link')
        previous_segment = pd.to_numeric(prev.adjustment_segment).fillna(0)
        same_numeric(frame.adjustment_segment, previous_segment + (~linked).astype(int),'segment sequence')
        expected_mark = frame.mark_close.copy()
        expected_mark.loc[linked] = prev.adjusted_mark_close[linked].astype(float) * (1 + move[linked])
        same_numeric(frame.adjusted_mark_close, expected_mark,'mark recurrence')
        same_numeric(frame.adjustment_scale, expected_mark / frame.mark_close,'common scale')
        for col in ['open','high','low','close']:
            same_numeric(frame[f'adjusted_{col}'], frame[col].where(frame.execution_eligible) * frame.adjustment_scale, col)
        switched = have_prior & frame.instrument_id.ne(prev.instrument_id)
        for ix in frame.index[switched]:
            actual_switches.add((prev.instrument_id[ix],frame.instrument_id[ix],str(frame.trade_date[ix].date())))
        next_tail = groups.tail(1).set_index('security_id')[tail.columns]
        unseen = tail[~tail.index.isin(next_tail.index)]
        tail = pd.concat([unseen,next_tail]) if len(unseen) else next_tail
        audits.append(dict(year=year, rows=len(frame), sessions=len(dates), linked=int(linked.sum()),
                           null_returns=int(move.isna().sum()), gap_anchors=int(is_gap.sum()),
                           cross_year_links=int((first & linked).sum()), security_code_changes=int(switched.sum()),
                           changed_nontrading_marks=int(marked.sum()), unpriced_nontrading_changes=int((~traded & contiguous & ~same_halt_mark & ~has_ref).sum())))
    if actual_switches != expected_switches:
        raise ValueError(f'Unreconciled issuer code switches: {actual_switches ^ expected_switches}')
    scripts = Path(__file__).parent
    source_hashes = {name: digest(scripts/name) for name in ['build_causal_adjusted_quotes.py','read_research_quotes.py','audit_causal_adjusted_quotes.py']}
    archive = DATA / 'causal-adjustment-build-sources-20261210-v1'
    verify_hash(archive/'build_causal_adjusted_quotes.py',manifest['builder_sha256'])
    verify_hash(archive/'read_research_quotes.py',manifest['reference_implementation_sha256'])
    if source_hashes['build_causal_adjusted_quotes.py'] != manifest['builder_sha256']:
        raise ValueError('Adjusted release builder changed')
    def math_function(path):
        tree = ast.parse(path.read_text())
        return ast.dump(next(node for node in tree.body
                             if isinstance(node,ast.FunctionDef) and node.name=='reference_gross'))
    if math_function(archive/'read_research_quotes.py') != math_function(scripts/'read_research_quotes.py'):
        raise ValueError('Current reference-price math differs from the frozen build source')
    return dict(protocol='causal_adjustment_independent_reconciliation_v1', passed=True,
                manifest_sha256=digest(adjusted/'manifest.json'), parent_manifest_sha256=digest(panel/'manifest.json'),
                archived_reference_implementation_sha256=manifest['reference_implementation_sha256'],
                identity_evidence_manifest_sha256=digest(IDENTITY/'manifest.json'), code_sha256=source_hashes,
                identity_switches=[dict(prior=a,successor=b,effective=c) for a,b,c in sorted(actual_switches)],
                years=audits, totals={k:sum(r[k] for r in audits) for k in audits[0] if k!='year'},
                reserved_partitions_opened=0, reserved_strategy_test_state='SEALED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=PARENT)
    parser.add_argument('--adjusted', type=Path, default=ADJUSTED)
    parser.add_argument('--receipt', type=Path, default=RECEIPT)
    args = parser.parse_args()
    result = verify(args.panel,args.adjusted)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(result['totals'])
