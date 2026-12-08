"""Audit every native non-trade stock-year against independent historical bars.

Only the dated history branch is decoded. Current quote metadata is skipped,
and dates are checked before any historical prices are decoded. No models run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request,build_opener,ProxyHandler

import pandas as pd

from index_build.bounded_json import bounded_historical_rows,authorized_quality_historical_rows
from index_build.sources import digest
from collect_full_history_evidence import write,SOURCE


URL='https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get'


def collect(output,workers,limit,candidate=None,authorization=None):
    if (output/'manifest.json').exists():raise ValueError('Source collection already frozen')
    output.mkdir(parents=True,exist_ok=True)
    for name in ['responses','selected','receipts','failures']:(output/name).mkdir(exist_ok=True)
    if candidate:
        if not authorization:raise ValueError('Explicit isolated QA authorization required')
        permission=json.loads(authorization.read_text());meta=json.loads((candidate/'manifest.json').read_text());parts=[]
        for r in meta['years']:
            path=candidate/f'year={r["year"]}/data.parquet'
            if digest(path)!=r['candidate_sha256']:raise ValueError('Changed isolated market candidate')
            parts.append(pd.read_parquet(path,columns=['security_id','instrument_id','trade_date','observed_trade']))
        f=pd.concat(parts,ignore_index=True)
        # Validate authorization even if the selected source has no no-trade rows.
        authorized_quality_historical_rows('{"rows":[]}',['rows'],str(f.trade_date.min().date()),str(f.trade_date.max().date()),permission)
    else:
        f=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','instrument_id','trade_date','observed_trade'])
        if f.trade_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Reserved stock observations forbidden')
    year_ends=f.groupby(f.trade_date.dt.year).trade_date.max().dt.strftime('%Y-%m-%d').to_dict()
    f=f.loc[~f.observed_trade].copy();f['year']=f.trade_date.dt.year
    jobs=f.groupby(['security_id','instrument_id','year']).agg(first=('trade_date','min'),last=('trade_date','max')).reset_index()
    # A whole-year request includes adjacent traded days for unit and price checks.
    rows=[dict(security_id=r.security_id,instrument_id=r.instrument_id,year=int(r.year),
        start=f'{r.year}-01-01',end=year_ends[int(r.year)] if candidate else f'{r.year}-12-31') for r in jobs.itertuples(index=False)]
    if limit:rows=rows[:limit]
    plan=dict(scope='authorized_isolated_market_nontrade_crosscheck' if candidate else 'pre2025_native_nontrade_stock_year_crosscheck',jobs=rows,
        source_release_sha256=digest(candidate/'manifest.json') if candidate else digest(SOURCE/'release.json'),source_code_sha256=digest(Path(__file__)),
        authorization_sha256=digest(authorization) if candidate else None,
        selector_sha256=digest(Path(__import__('index_build.bounded_json',fromlist=['x']).__file__)),
        new_fits=0,new_backtests=0,decoded_reserved_market_rows=0)
    plan_path=output/'plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text())!=plan:raise ValueError('Resume code or source plan changed')
    else:write(plan_path,plan)
    def one(job):
        symbol=job['instrument_id'].replace('.','');stem=f'{job["instrument_id"]}_{job["year"]}'
        params=dict(_var=f'kline_day{job["year"]}',param=f'{symbol},day,{job["start"]},{job["end"]},320,',r='0.8205512681390605')
        receipt=output/'receipts'/f'{stem}.json';raw=output/'responses'/f'{stem}.bin';selected=output/'selected'/f'{stem}.json'
        if receipt.exists():
            meta=json.loads(receipt.read_text())
            if meta['params']!=params or meta['raw_sha256']!=digest(raw) or meta['selected_sha256']!=digest(selected):raise ValueError('Changed historical source cache')
            return meta
        for attempt in range(3):
            try:
                body=build_opener(ProxyHandler({})).open(Request(URL+'?'+urlencode(params),headers={'User-Agent':'Mozilla/5.0'}),timeout=15).read()
                bars,projection=(authorized_quality_historical_rows(body,['data',symbol,'day'],job['start'],job['end'],permission)
                    if candidate else bounded_historical_rows(body,['data',symbol,'day'],job['start'],job['end']))
                dates=[r[0] for r in bars]
                if len(set(dates))!=len(dates):raise ValueError('Duplicate independent historical date')
                raw.write_bytes(body);write(selected,bars)
                meta=dict(**job,status='CAPTURED' if bars else 'CAPTURED_NO_REQUESTED_ROWS',params=params,url=URL,
                    rows=len(bars),raw_sha256=digest(raw),selected_sha256=digest(selected),
                    retrieved_at=datetime.now(timezone.utc).isoformat(),**projection)
                write(receipt,meta);return meta
            except Exception as e:
                note=dict(**job,status='FAILED',attempt=attempt,error=type(e).__name__+': '+str(e)[:200])
                path=output/'failures'/f'{stem}_{time.time_ns()}.json';write(path,note)
                if attempt<2:time.sleep(.5*(attempt+1))
        return note
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(one,rows)):
            results.append(result)
            if i%100==0:print('Independent native trade calendar',i+1,'/',len(rows),
                'captured',sum(r['status']!='FAILED' for r in results),'failed',sum(r['status']=='FAILED' for r in results),flush=True)
    pd.DataFrame([{k:v for k,v in r.items() if k!='params'} for r in results]).to_csv(output/'receipt_summary.csv',index=False)
    write(output/'manifest.json',dict(scope=plan['scope'],planned=len(rows),successful=sum(r['status']!='FAILED' for r in results),
        failed=sum(r['status']=='FAILED' for r in results),new_fits=0,new_backtests=0,
        decoded_reserved_market_rows=sum(r.get('decoded_reserved_market_rows',0) for r in results),
        factor_or_label_columns_decoded=0,strategy_outcomes_evaluated=0,
        plan_sha256=digest(plan_path),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--candidate',type=Path);p.add_argument('--authorization',type=Path)
    a=p.parse_args();collect(a.output,a.workers,a.limit,a.candidate,a.authorization)
