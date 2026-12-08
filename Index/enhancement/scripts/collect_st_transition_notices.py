"""Collect dated primary notices around every native historical ST transition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from shutil import copy2
import subprocess
from urllib.request import Request,build_opener,ProxyHandler

import pandas as pd

from index_build.sources import digest
from collect_full_history_evidence import SOURCE,write
from collect_cninfo_history_proofs import post,API


def run(output,identity_cache):
    if output.exists():raise ValueError('Use a new immutable ST source directory')
    output.mkdir(parents=True)
    for name in ['queries','identities','pdf','text']:(output/name).mkdir()
    for p in (identity_cache/'identities').glob('*.json'):copy2(p,output/'identities'/p.name)
    f=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','instrument_id','exchange','trade_date','is_st'])
    if f.trade_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Reserved stock observations forbidden')
    f=f.loc[f.exchange.ne('bj')].sort_values(['security_id','trade_date'])
    previous=f.groupby('security_id').is_st.shift()
    t=f.loc[previous.notna()&f.is_st.ne(previous)].copy();t['previous_is_st']=previous.loc[t.index]
    t['trade_date']=t.trade_date.dt.strftime('%Y-%m-%d');t.to_csv(output/'native_transitions.csv',index=False)
    def identity(code):
        try:
            obj=post(output/'identities'/f'{code}.json','https://www.cninfo.com.cn/new/information/topSearch/query',
                dict(keyWord=code,maxSecNum=10,maxListNum=5))
            values=[v['orgId'] for v in obj if v.get('code')==code and v.get('category')=='A股']
            if len(values)>1:raise ValueError('Ambiguous issuer metadata')
            return code,values[0] if values else None
        except Exception as e:
            write(output/'identities'/f'{code}.failure.json',dict(error=type(e).__name__+': '+str(e)[:150]));return code,None
    with ThreadPoolExecutor(max_workers=4) as pool:orgs=dict(pool.map(identity,sorted(set(t.instrument_id.str[3:]))))
    def query(row):
        code=row.instrument_id[3:];day=row.trade_date;exchange=row.instrument_id[:2]
        org=orgs[code] or ('gssh0' if exchange=='sh' else 'gssz0')+code
        params=dict(pageNum=1,pageSize=30,column='sse' if exchange=='sh' else 'szse',tabName='fulltext',
            plate='sh' if exchange=='sh' else 'sz',stock=code+','+org,searchkey='',secid='',category='',trade='',
            seDate=str((pd.Timestamp(day)-pd.Timedelta(days=30)).date())+'~'+day,
            sortName='time',sortType='desc',isHLtitle='true')
        selected=[];seen=set()
        try:
            for page in range(1,5):
                params['pageNum']=page
                path=output/'queries'/f'{code}_{day}_{page}.json';obj=post(path,API,params)
                notices=obj.get('announcements') or [];ids=[str(n['announcementId']) for n in notices]
                if len(notices)>30 or set(ids)&seen:raise ValueError('Repeated CNINFO page')
                seen.update(ids)
                for n in notices:
                    date=str(pd.Timestamp(n['announcementTime'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date())
                    if n['secCode']!=code or not params['seDate'][:10]<=date<=day:raise ValueError('Issuer/date mismatch')
                    title=n['announcementTitle']
                    if not any(v in title for v in ['风险警示','特别处理','恢复上市','退市整理']):continue
                    selected.append(dict(instrument_id=row.instrument_id,trade_date=day,expected_is_st=int(row.is_st),
                        article_code='CNI'+str(n['announcementId']),notice_date=date,title=title,
                        pdf_url='https://static.cninfo.com.cn/'+n['adjunctUrl'].lstrip('/'),query_sha256=digest(path)))
                if not obj.get('hasMore'):break
            else:raise ValueError('ST announcement pagination limit')
            return selected,dict(instrument_id=row.instrument_id,trade_date=day,status='CAPTURED',selected=len(selected))
        except Exception as e:return [],dict(instrument_id=row.instrument_id,trade_date=day,status='FAILED',error=type(e).__name__+': '+str(e)[:160])
    notices=[];receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(rows,receipt) in enumerate(pool.map(query,t.itertuples(index=False))):
            notices.extend(rows);receipts.append(receipt)
            if i%100==0:print('Historical ST transition notices',i+1,'/',len(t),flush=True)
    pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    notices=pd.DataFrame(notices);notices.to_csv(output/'notices.csv',index=False)
    def document(row):
        pdf=output/'pdf'/f'{row.article_code}.pdf';text=output/'text'/f'{row.article_code}.txt'
        try:
            body=build_opener(ProxyHandler({})).open(Request(row.pdf_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read()
            if not body.startswith(b'%PDF'):raise ValueError('Not PDF')
            pdf.write_bytes(body);p=subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
            if b'Missing language pack' in p.stderr:raise ValueError('Missing CJK mapping')
            return dict(article_code=row.article_code,status='CAPTURED',pdf_url=row.pdf_url,pdf_sha256=digest(pdf),text_sha256=digest(text))
        except Exception as e:return dict(article_code=row.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:160])
    docs=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,receipt in enumerate(pool.map(document,notices.drop_duplicates('article_code').itertuples(index=False))):
            docs.append(receipt)
            if i%250==0:print('Historical ST primary PDFs',i+1,'/',notices.article_code.nunique(),flush=True)
    pd.DataFrame(docs).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='pre2025_risk_warning_metadata_only',transitions=len(t),new_fits=0,new_backtests=0,
        source_release_sha256=digest(SOURCE/'release.json'),source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['output','identity-cache']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.output,a.identity_cache)
