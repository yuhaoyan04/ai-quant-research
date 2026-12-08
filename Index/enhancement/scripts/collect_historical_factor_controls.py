"""Capture bounded raw/HFQ historical controls; never decode live quote branches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request,build_opener,ProxyHandler

import pandas as pd

from index_build.bounded_json import bounded_historical_rows
from index_build.sources import digest
from collect_full_history_evidence import write
from collect_independent_trade_calendar import URL


def run(audit,output):
    if output.exists():raise ValueError('Use a fresh factor-control source directory')
    output.mkdir(parents=True)
    for n in ['responses','selected','receipts']:(output/n).mkdir()
    f=pd.read_csv(audit/'unresolved_reference_rows.csv');jobs=[]
    for row in f.itertuples(index=False):
        for adjust in ['', 'hfq']:
            jobs.append(dict(instrument_id=row.instrument_id,start=row.previous_date,end=row.trade_date,adjust=adjust))
    if not all('2006-01-01'<=j['start']<=j['end']<'2025-01-01' for j in jobs):raise ValueError('Historical-only controls required')
    def one(job):
        symbol=job['instrument_id'].replace('.','');adjust=job['adjust'];stem=f'{job["instrument_id"]}_{job["end"]}_{adjust or "raw"}'
        params=dict(_var='kline_day'+adjust+job['end'][:4],param=f'{symbol},day,{job["start"]},{job["end"]},640,{adjust}',r='0.8205512681390605')
        for attempt in range(3):
            try:
                body=build_opener(ProxyHandler({})).open(Request(URL+'?'+urlencode(params),headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read()
                rows,projection=bounded_historical_rows(body,['data',symbol,adjust+'day'],job['start'],job['end'])
                if not rows or not any(r[0]==job['end'] for r in rows):raise ValueError('No target historical control')
                raw=output/'responses'/f'{stem}.bin';selected=output/'selected'/f'{stem}.json';raw.write_bytes(body);write(selected,rows)
                result=dict(**job,status='CAPTURED',params=params,raw_sha256=digest(raw),selected_sha256=digest(selected),
                    retrieved_at=datetime.now(timezone.utc).isoformat(),rows=len(rows),**projection)
                write(output/'receipts'/f'{stem}.json',result);return result
            except Exception as e:
                error=type(e).__name__+': '+str(e)[:180]
                if attempt<2:time.sleep(.5*(attempt+1))
        return dict(**job,status='FAILED',error=error)
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(one,jobs)):
            receipts.append(r)
            if i%60==0:print('Historical factor controls',i+1,'/',len(jobs),flush=True)
    pd.DataFrame([{k:v for k,v in r.items() if k!='params'} for r in receipts]).to_csv(output/'receipt_summary.csv',index=False)
    write(output/'manifest.json',dict(scope='pre2025_historical_raw_hfq_crosscheck_no_fits',new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.output)
