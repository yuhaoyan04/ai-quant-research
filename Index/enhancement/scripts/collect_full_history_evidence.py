"""Retrieve bounded raw BSE references and historical actual-rights metadata only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import build_opener,ProxyHandler,Request

import pandas as pd

from index_build.history_quality import parse_bounded_sohu,actual_rights_terms
from index_build.sources import digest
from index_paths import ENHANCEMENT,WORKSPACE


SOURCE=WORKSPACE/'A-Share/data/processed/a_share_audited_research_v60'
FIELDS=['SECURITY_CODE','SECUCODE','PLACING_RATIO','ISSUE_PRICE','TOTAL_SHARES_BEFORE','ISSUE_NUM',
        'TOTAL_SHARES_AFTER','EQUITY_RECORD_DATE','PAY_START_DATE','PAY_END_DATE','LISTING_DATE',
        'EX_DIVIDEND_DATE','FIRST_NOTICE_DATE','TOTAL_RAISE_FUNDS']


def decode_json(body):
    for encoding in ['utf-8-sig','gb18030']:
        try:return json.loads(body.decode(encoding))
        except (UnicodeDecodeError,json.JSONDecodeError):pass
    raise ValueError('Historical source is not UTF-8 or GB18030 JSON')


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def capture(path,url,params):
    receipt=path.with_suffix('.receipt.json')
    if path.exists() and receipt.exists():
        info=json.loads(receipt.read_text())
        if info['params']!=params or info['sha256']!=digest(path):raise ValueError('Cached source changed')
        return decode_json(path.read_bytes()),info
    error=''
    for attempt in range(3):
        try:
            req=Request(url+'?'+urlencode(params),headers={'User-Agent':'Mozilla/5.0'})
            body=build_opener(ProxyHandler({})).open(req,timeout=20).read()
            obj=decode_json(body);path.write_bytes(body)
            info=dict(url=url,params=params,sha256=digest(path),retrieved_at=datetime.now(timezone.utc).isoformat())
            write(receipt,info);return obj,info
        except Exception as exc:error=type(exc).__name__+': '+str(exc)[:300];time.sleep(attempt+.2)
    raise RuntimeError(error)


def collect(output,workers):
    output.mkdir(parents=True,exist_ok=True)
    for sub in ['quotes','rights']:(output/sub).mkdir(exist_ok=True)
    audit=pd.read_csv(SOURCE/'action_audit.csv');u=audit.loc[audit.action_evidence.eq('unconfirmed_break')]
    jobs=[(code,f.trade_date.min(),f.trade_date.max()) for code,f in u.loc[u.instrument_id.str.startswith('bj.')].groupby('instrument_id')]
    def quote(job):
        code,start,end=job;path=output/'quotes'/f'{code}.json'
        params=dict(code='cn_'+code.split('.')[1],start=start.replace('-',''),end=end.replace('-',''),stat=1,order='D',period='d',rt='json')
        try:
            obj,info=capture(path,'https://q.stock.sohu.com/hisHq',params)
            f=parse_bounded_sohu(obj,start,end);f['instrument_id']=code;f['source_sha256']=info['sha256']
            return f,dict(instrument_id=code,status='ok',rows=len(f),sha256=info['sha256'])
        except Exception as exc:return pd.DataFrame(),dict(instrument_id=code,status='failed',error=repr(exc))
    frames=[];records=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(f,record) in enumerate(pool.map(quote,jobs)):
            records.append(record)
            if not f.empty:frames.append(f)
            if i%20==0:print('Bounded BSE evidence',i+1,'/',len(jobs),flush=True)
    if frames:pd.concat(frames,ignore_index=True).to_parquet(output/'bse_quotes.parquet',index=False)
    pd.DataFrame(records).to_csv(output/'bse_receipts.csv',index=False)
    rows=[];page=1;count=None
    while True:
        params=dict(reportName='RPT_IPO_ALLOTMENT',columns=','.join(FIELDS),quoteColumns='',pageSize=500,pageNumber=page,
                    filter="(EX_DIVIDEND_DATE>='2006-01-01')(EX_DIVIDEND_DATE<'2025-01-01')",
                    sortColumns='EX_DIVIDEND_DATE,SECURITY_CODE',sortTypes='1,1')
        obj,_=capture(output/'rights'/f'page-{page}.json','https://datacenter-web.eastmoney.com/api/data/v1/get',params)
        if obj.get('success') is not True:raise ValueError(obj.get('message'))
        result=obj['result'];count=result['count']
        for row in result['data']:
            if set(row)!=set(FIELDS) or not '2006-01-01'<=row['EX_DIVIDEND_DATE'][:10]<'2025-01-01':raise ValueError('Unexpected fields or dates')
        rows.extend(result['data'])
        if page>=result['pages']:break
        page+=1;time.sleep(.2)
    if len(rows)!=count:raise ValueError('Incomplete rights metadata pages')
    rights=actual_rights_terms(pd.DataFrame(rows));rights.to_parquet(output/'rights_actual.parquet',index=False)
    write(output/'manifest.json',dict(scope='data_only_bounded_reference_and_action_evidence',holdout_accessed=False,
        new_models=0,new_backtests=0,source_release_sha256=digest(SOURCE/'release.json'),
        planned_bse_securities=len(jobs),successful_bse_securities=sum(r['status']=='ok' for r in records),
        rights_records=len(rights),source_code_sha256=digest(Path(__file__)),
        numerical_contract_sha256=digest(Path(__import__('index_build.history_quality',fromlist=['x']).__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='manifest.json'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();collect(a.output,a.workers)
