"""Free exchange HISTORICAL financing/short balances, never broker locates.

One request/second/host; archive source responses and exact requested dates.
Authorized2024-12-31 through2026-11-25 only. Positive past market borrow is a constrained
availability proxy, not permission to borrow that quantity from a broker.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from io import BytesIO
import hashlib,json,threading,time,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from quant_research.ingest import ROOT

P=ROOT/'data/processed/a_share_final_holdout_v66/borrow_market'
LOCK=threading.Lock();NEXT={};BLOCKED=set()


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def parse(content,market,day):
    if market=='sse':
        data=json.loads(content);rows=data.get('result',[])
        if not rows:raise ValueError('Empty historical SSE result')
        f=pd.DataFrame(rows)
        if set(f.opDate.astype(str).str.replace('-',''))!={day}:raise ValueError('Returned date differs from request')
        g=f.rename(columns={'stockCode':'instrument_id','securityAbbr':'name','rqyl':'borrow_shares',
                            'rqylje':'borrow_value','rqmcl':'sold_shares','rzye':'financing_value'})
        g=g.loc[g.instrument_id.astype(str).str.startswith('6')].copy()
        g['instrument_id']='sh.'+g.instrument_id.astype(str).str.zfill(6)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            f=pd.read_excel(BytesIO(content),dtype=str)
        if len(f.columns)!=8:raise ValueError('Unexpected historical SZSE schema')
        f.columns=['code','name','financing_buy','financing_value','sold_shares','borrow_shares','borrow_value','total']
        g=f.loc[f.code.str.fullmatch(r'[03]\d{5}',na=False)].copy()
        g['instrument_id']='sz.'+g.code.str.zfill(6)
    if not len(g):raise ValueError('No historical A-share rows')
    for c in ('borrow_shares','borrow_value','sold_shares','financing_value'):
        g[c]=pd.to_numeric(g[c].astype(str).str.replace(',',''),errors='coerce')
        # SSE's older JSON includes rqylje:null even though rqyl is complete.
        # Keep the source value missing; never invent zero reported market value.
        if (g[c]<0).any() or (c!='borrow_value' and not np.isfinite(g[c]).all()):
            raise ValueError('Invalid borrowing statistic')
    if not np.allclose(g.borrow_shares,np.round(g.borrow_shares),atol=1e-7,rtol=0):raise ValueError('Borrow quantity must be actual shares')
    g['borrow_shares']=g.borrow_shares.astype('int64');g['sold_shares']=g.sold_shares.astype('int64')
    g['trade_date']=pd.Timestamp(day).date()
    if g.instrument_id.duplicated().any():raise ValueError('Duplicate exchange/date/security')
    return g[['trade_date','instrument_id','name','borrow_shares','borrow_value','sold_shares','financing_value']]


def one(market,day):
    folder=P/market;folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/f'{day}.json';raw=folder/f'{day}.response';table=folder/f'{day}.parquet'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old.get('status')=='saved' and raw.exists() and table.exists():
            assert sha(raw)==old['raw_sha256'] and sha(table)==old['table_sha256']
            return old
    if market=='sse':
        url='https://query.sse.com.cn/marketdata/tradedata/queryMargin.do'
        params={'isPagination':'true','tabType':'mxtype','detailsDate':day,'stockCode':'','pageHelp.pageSize':'5000','pageHelp.pageNo':'1'}
        referer='https://www.sse.com.cn/'
    else:
        url='https://www.szse.cn/api/report/ShowReport'
        params={'SHOWTYPE':'xlsx','CATALOGID':'1837_xxpl','txtDate':f'{day[:4]}-{day[4:6]}-{day[6:]}','tab2PAGENO':'1','TABKEY':'tab2'}
        referer='https://www.szse.cn/disclosure/margin/margin/index.html'
    error=None
    for attempt in range(3):
        with LOCK:
            if market in BLOCKED:return dict(market=market,day=day,status='host_blocked_no_bypass')
            now=time.monotonic();when=max(now,NEXT.get(market,now));NEXT[market]=when+1.
        time.sleep(max(0,when-time.monotonic()))
        try:
            r=requests.get(url,params=params,headers={'Referer':referer,'User-Agent':'Mozilla/5.0'},timeout=25)
            if r.status_code==403:
                with LOCK:BLOCKED.add(market)
                r.raise_for_status()
            if r.status_code==429:
                with LOCK:NEXT[market]=max(NEXT.get(market,0),time.monotonic()+45)
            r.raise_for_status();frame=parse(r.content,market,day)
            raw.write_bytes(r.content);frame.to_parquet(table,index=False)
            result=dict(market=market,day=day,status='saved',rows=len(frame),positive_borrow_rows=int(frame.borrow_shares.gt(0).sum()),
                borrow_value_missing_rows=int(frame.borrow_value.isna().sum()),
                raw_sha256=sha(raw),table_sha256=sha(table),request_url=r.url,
                retrieved_at=datetime.now(timezone.utc).isoformat(),broker_inventory_observed=False)
            save(receipt,result);return result
        except Exception as e:
            error=repr(e)
            if attempt<2:time.sleep(3*(attempt+1))
    return dict(market=market,day=day,status='download_or_parse_failed',error=error)


def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=6);args=a.parse_args()
    P.mkdir(parents=True,exist_ok=True)
    c=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet',filters=[('cal_date','>=','2024-12-31'),('cal_date','<=','2026-11-25')])
    days=sorted(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y%m%d').unique())
    assert days[0]=='20241231' and days[-1]=='20261125'
    jobs=[(market,day) for day in days for market in ('sse','szse')];results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(one,*job):job for job in jobs}
        for f in as_completed(pending):
            market,day=pending[f]
            try:results.append(f.result())
            except Exception as error:results.append(dict(market=market,day=day,status='worker_failed',error=repr(error)))
            if len(results)%20==0 or len(results)==len(jobs):
                counts=pd.Series([r['status'] for r in results]).value_counts().to_dict()
                save(P/'progress.json',dict(planned=len(jobs),finished=len(results),status_counts=counts,results=results,holdout_accessed=True))
                print('Exchange borrow archive',len(results),'/',len(jobs),counts,flush=True)
    save(P/'manifest.json',dict(planned=len(jobs),results=sorted(results,key=lambda x:(x['day'],x['market'])),holdout_accessed=True,broker_inventory_observed=False))


if __name__=='__main__':main()
