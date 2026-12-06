"""Validate and extract frozen2025/26 raw five-minute windows, never old labels."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,os,multiprocessing
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.full_market_minute_view import validate_bars
from build_raw_windows_v49 import derive
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66/windows'
BASE=ROOT/'data/processed/a_share_research_20060104_20261125_v1/five_minute'
CTX={}
COLS=['security_id','instrument_id','trade_date','timestamp','open','high','low','close','shares','amount','quote_valid','trades_valid']


def one(task):
    part,chosen=task;meta=CTX['manifest']['bar_partitions'][str(part)];src=BASE/meta['path']
    path=P/'chunks'/f'{part}.parquet';receipt=path.with_suffix('.json')
    if receipt.exists():
        r=json.loads(receipt.read_text());assert r['parent_sha256']==meta['sha256'] and r['sha256']==digest(path);return r
    assert digest(src)==meta['sha256']
    f=pd.read_parquet(src,columns=COLS,filters=[('trade_date','>=',pd.Timestamp('2025-01-01')),('trade_date','<=',pd.Timestamp('2026-11-25'))])
    f=f.merge(chosen[['instrument_id','trade_date']],on=['instrument_id','trade_date'],how='inner',validate='many_to_one')
    assert f.trade_date.between('2025-01-01','2026-11-25').all()
    f['qfq_multiplier']=1.;f=validate_bars(f)
    tail=derive(f);tail['clock']='close'
    op=f.loc[f.timestamp.dt.strftime('%H:%M').eq('09:35')].copy();op['clock']='open';op['decision_quote']=float('nan');op['prefix_zero']=False
    out=pd.concat([tail,op],ignore_index=True)
    out.to_parquet(path,index=False)
    r=dict(partition=int(part),rows=len(out),bars_checked=len(f),raw_source=str(src.relative_to(ROOT)),parent_sha256=meta['sha256'],
        source_sha256=digest(__file__),sha256=digest(path),invalid_price_bars=int(f.price_quality_invalid.sum()),invalid_quantity_bars=int(f.quantity_quality_invalid.sum()),holdout_accessed=True)
    write_json(receipt,r);return r


def main():
    P.mkdir(parents=True,exist_ok=True);(P/'chunks').mkdir(exist_ok=True)
    CTX['manifest']=json.loads((BASE/'manifest.json').read_text())
    index=pd.read_parquet(BASE/'security_days.parquet',columns=['instrument_id','trade_date','bar_partition'],filters=[('trade_date','>=',pd.Timestamp('2025-01-01')),('trade_date','<=',pd.Timestamp('2026-11-25'))])
    assert not index.duplicated(['instrument_id','trade_date']).any()
    tasks=[(part,g) for part,g in index.groupby('bar_partition',sort=True)];records=[]
    freeze_plan(P/'plan.json',dict(parent_manifest_sha256=digest(BASE/'manifest.json'),index_sha256=digest(BASE/'security_days.parquet'),
        source_sha256=digest(__file__),partitions=len(tasks),stock_days=len(index),holdout_accessed=True))
    with ProcessPoolExecutor(max_workers=32,mp_context=multiprocessing.get_context('fork')) as pool:
        for n,r in enumerate(pool.map(one,tasks,chunksize=8),1):
            records.append(r)
            if n%100==0 or n==len(tasks):print('Frozenminute partitions',n,'/',len(tasks),flush=True)
    parts=[pd.read_parquet(P/'chunks'/f"{r['partition']}.parquet") for r in records]
    f=pd.concat(parts,ignore_index=True).sort_values(['clock','trade_date','security_id'])
    assert not f.duplicated(['security_id','trade_date','clock']).any()
    f.to_parquet(P/'raw_windows.parquet',index=False)
    freeze_plan(P/'manifest.json',dict(records=records,rows=len(f),bars_checked=sum(r['bars_checked'] for r in records),
        source_sha256=digest(__file__),sha256=digest(P/'raw_windows.parquet'),holdout_accessed=True,
        quote_quality_sha256=digest(ROOT/'src/quant_research/full_market_minute_view.py')))


if __name__=='__main__':main()
