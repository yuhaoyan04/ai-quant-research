"""Locate outstanding price connections relative to CSI 1000 historical month-end baskets."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from collect_full_history_evidence import write
from index_build.sources import digest


def run(gaps, weights, output):
    if output.exists():
        raise ValueError('Use a fresh membership audit directory')
    cases = pd.read_csv(gaps)
    if cases.duplicated(['instrument_id','trade_date']).any() or not cases.trade_date.lt('2025-01-01').all():
        raise ValueError('Expected unique historical price connections')
    snapshots = pd.read_parquet(weights, columns=['weight_as_of','instrument_id','normalized_benchmark_weight'],
        filters=[('index_code','=','000852'), ('weight_as_of','<','2025-01-01')])
    if snapshots.duplicated(['weight_as_of','instrument_id']).any() or not snapshots.normalized_benchmark_weight.gt(0).all():
        raise ValueError('Invalid historical snapshot constituents')
    baskets = {d: set(g.instrument_id) for d,g in snapshots.groupby('weight_as_of')}
    if (any(len(b)!=1000 for b in baskets.values()) or
            not np.allclose(snapshots.groupby('weight_as_of').normalized_benchmark_weight.sum(),1,atol=1e-8,rtol=0)):
        raise ValueError('Incomplete historical basket')
    dates = pd.Index(sorted(baskets))
    rows = []
    for r in cases.itertuples():
        i = dates.searchsorted(r.trade_date)
        prior = dates[i-1] if i else None
        following = dates[i] if i<len(dates) else None
        rows.append(dict(instrument_id=r.instrument_id, trade_date=r.trade_date,
            prior_snapshot=prior, next_snapshot=following,
            in_prior_snapshot=r.instrument_id in baskets[prior] if prior else None,
            in_next_snapshot=r.instrument_id in baskets[following] if prior and following else None,
            status='BRACKETED_BY_SNAPSHOTS' if prior and following else 'OUTSIDE_SNAPSHOT_COVERAGE'))
    ledger = pd.DataFrame(rows, columns=['instrument_id', 'trade_date', 'prior_snapshot',
        'next_snapshot', 'in_prior_snapshot', 'in_next_snapshot', 'status'])
    output.mkdir(parents=True)
    ledger.to_csv(output/'membership_checks.csv',index=False)
    inside = ledger.loc[ledger.status.eq('BRACKETED_BY_SNAPSHOTS')]
    write(output/'summary.json',dict(index_code='000852',gap_count=len(ledger),first_snapshot=dates[0],last_snapshot=dates[-1],
        before_first_snapshot=int(ledger.trade_date.lt(dates[0]).sum()),bracketed=len(inside),
        absent_in_both=int((inside.in_prior_snapshot.eq(False) & inside.in_next_snapshot.eq(False)).sum()),
        daily_membership_certified=False,source_gaps_sha256=digest(gaps),source_weights_sha256=digest(weights),
        new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),
        files={f.name:digest(f) for f in output.iterdir()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['gaps','weights','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    run(a.gaps,a.weights,a.output)
