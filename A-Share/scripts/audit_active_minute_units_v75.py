"""Trace every raw VWAP unit/range conflict through the effective source choice."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.full_market_minute_view import validate_bars

BASE=ROOT/'data/processed/a_share_data_integrity_v75'
DATA=ROOT/'data/processed/a_share_audited_research_v60'
RAW=ROOT/'data/processed/a_share_research_20060104_20261125_v1/five_minute'
C={}


def one(row):
    part=row['part'];meta=C['manifest']['bar_partitions'][part]
    f=pd.read_parquet(RAW/meta['path'],columns=['security_id','instrument_id','trade_date','timestamp','open','high','low','close','shares','amount','quote_valid','trades_valid'],filters=[('trade_date','<',pd.Timestamp('2025-01-01'))])
    qty=np.isfinite(f.shares)&np.isfinite(f.amount)&f.shares.gt(0)&f.amount.gt(0);vwap=f.amount/f.shares.where(qty)
    bad=f.loc[f.trades_valid&qty&((vwap<f.low-.010001)|(vwap>f.high+.010001))].copy()
    require(len(bad)==row['tradable_vwap_conflicts'],'VWAP source count changed')
    active=C['index'].get(int(part))
    if active is None:return dict(part=part,raw=len(bad),selected=0,overridden=0,effective_quarantined=0,tail_quarantined=0)
    selected=bad.merge(active,on=['instrument_id','trade_date'],how='inner',validate='many_to_one')
    daykeys=pd.MultiIndex.from_frame(selected[['instrument_id','trade_date']])
    overridden=selected.instrument_id.str.startswith('bj.').to_numpy()|daykeys.isin(C['overrides'])
    retained=selected.loc[~overridden].copy();retained['qfq_multiplier']=1.
    checked=validate_bars(retained)
    require(not checked.trades_valid.any(),'A raw unit conflict survives the effective minute contract')
    tails=retained.loc[retained.timestamp.dt.hour.eq(14)&retained.timestamp.dt.minute.eq(55)]
    if len(tails):
        loc=C['window_index'].get_indexer(pd.MultiIndex.from_frame(tails[['instrument_id','trade_date']]))
        found=C['windows'].iloc[loc[loc>=0]]
        usable=found.quote_valid.fillna(False)&found.trades_valid.fillna(False)&found.shares.gt(0)&found.amount.gt(0)
        require(not usable.any(),'Conflicting raw VWAP entered a label/execution endpoint')
    return dict(part=part,raw=len(bad),selected=len(selected),overridden=int(overridden.sum()),effective_quarantined=len(retained),tail_quarantined=len(tails))


def main(workers=24):
    C['manifest']=json.loads((RAW/'manifest.json').read_text())
    idx=pd.read_parquet(RAW/'security_days.parquet',columns=['instrument_id','trade_date','bar_partition'],filters=[('trade_date','<',pd.Timestamp('2025-01-01'))])
    C['index']={int(p):g[['instrument_id','trade_date']] for p,g in idx.groupby('bar_partition')}
    restored=pd.read_parquet(DATA/'restored_raw_bars.parquet',columns=['instrument_id','trade_date']);C['overrides']=pd.MultiIndex.from_frame(restored.drop_duplicates())
    C['windows']=pd.read_parquet(DATA/'raw_windows.parquet',columns=['instrument_id','trade_date','quote_valid','trades_valid','shares','amount'])
    C['window_index']=pd.MultiIndex.from_frame(C['windows'][['instrument_id','trade_date']])
    require(not C['window_index'].has_duplicates,'Duplicate active tail endpoints')
    C['window_index'].get_indexer(C['window_index'][:1])
    paths=list((BASE/'minute_parts').glob('*.json'))
    print('Loading raw-minute audit receipts',len(paths),flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:tasks=list(pool.map(lambda p:json.loads(p.read_text()),paths))
    pd.DataFrame(tasks).to_parquet(BASE/'minute_source_inventory.parquet',index=False)
    tasks=[r for r in tasks if r['tradable_vwap_conflicts']]
    print('Tracing VWAP source-conflict partitions',len(tasks),flush=True)
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,t) for t in tasks]):
            results.append(future.result())
            if len(results)%1000==0:print('Active unit tracing',len(results),'/',len(tasks),flush=True)
    pd.DataFrame(results).to_csv(BASE/'active_minute_unit_sources.csv',index=False)
    counts={n:sum(r[n] for r in results) for n in ['raw','selected','overridden','effective_quarantined','tail_quarantined']}
    require(counts['selected']==counts['overridden']+counts['effective_quarantined'],'Unclassified active unit conflict')
    (BASE/'active_minute_unit_acceptance.json').write_text(json.dumps(dict(status='PASS',counts=counts,raw_anomalies_retained=True,
        holdout_rows_decoded=0,source_sha256=sha256(__file__),view_contract_sha256=sha256(ROOT/'src/quant_research/full_market_minute_view.py')),indent=2)+'\n')
    print('Active minute unit classification complete:',counts,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);main(p.parse_args().workers)
