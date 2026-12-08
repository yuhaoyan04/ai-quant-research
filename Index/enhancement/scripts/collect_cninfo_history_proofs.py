"""Collect missing historical issuer proofs directly from CNINFO, with dated bounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import Request,build_opener,ProxyHandler

import pandas as pd

from index_build.sources import digest
from collect_full_history_evidence import write


API='https://www.cninfo.com.cn/new/hisAnnouncement/query'


def post(path,url,params):
    if path.exists() and path.with_suffix('.receipt.json').exists():
        receipt=json.loads(path.with_suffix('.receipt.json').read_text())
        if receipt['url']!=url or receipt['params']!=params or receipt['sha256']!=digest(path):raise ValueError('CNINFO cache receipt changed')
        return json.loads(path.read_bytes())
    request=Request(url,data=urlencode(params).encode(),headers={
        'User-Agent':'Mozilla/5.0','Referer':'https://www.cninfo.com.cn/',
        'Content-Type':'application/x-www-form-urlencoded; charset=UTF-8'})
    for attempt in range(3):
        try:
            body=build_opener(ProxyHandler({})).open(request,timeout=25).read();break
        except Exception:
            if attempt==2:raise
            time.sleep(attempt+1)
    obj=json.loads(body);path.write_bytes(body)
    write(path.with_suffix('.receipt.json'),dict(url=url,params=params,sha256=digest(path),
        retrieved_at=datetime.now(timezone.utc).isoformat()))
    return obj


def collect(audit,output,identity_cache=None):
    if output.exists():raise ValueError('Use a new immutable CNINFO directory')
    output.mkdir(parents=True)
    for name in ['queries','pdf','text','identities']:(output/name).mkdir()
    if identity_cache:
        from shutil import copy2
        for p in (identity_cache/'identities').glob('*.json'):
            copy2(p,output/'identities'/p.name)
    targets=pd.read_csv(audit/'unresolved_reference_rows.csv');targets=targets.loc[~targets.instrument_id.str.startswith('bj.')]
    if not targets.trade_date.lt('2025-01-01').all():raise ValueError('Reserved observations forbidden')
    def identity(code):
        try:
            obj=post(output/'identities'/f'{code}.json','https://www.cninfo.com.cn/new/information/topSearch/query',
                dict(keyWord=code,maxSecNum=10,maxListNum=5))
            matches=[r for r in obj if r.get('code')==code and r.get('category')=='A股']
            if len(matches)>1:raise ValueError('Ambiguous CNINFO issuer identity')
            return code,matches[0]['orgId'] if matches else None
        except Exception as e:
            write(output/'identities'/f'{code}.failure.json',dict(status='FAILED_IDENTITY_LOOKUP',error=type(e).__name__+': '+str(e)[:180]))
            return code,None
    codes=sorted(set(targets.instrument_id.str[3:]))
    with ThreadPoolExecutor(max_workers=4) as pool:orgs=dict(pool.map(identity,codes))
    def one(row):
        code=row.instrument_id[3:];day=row.trade_date;exchange=row.instrument_id[:2]
        org=orgs[code] or (('gssh0' if exchange=='sh' else 'gssz0')+code)
        # CNINFO silently ignores pagination when an unsupported pageSize is
        # supplied. Its supported size is 30; repeated pages are also rejected.
        params=dict(pageNum=1,pageSize=30,column='sse' if exchange=='sh' else 'szse',tabName='fulltext',
            plate='sh' if exchange=='sh' else 'sz',stock=code+','+org,searchkey='',secid='',category='',trade='',
            seDate=str((pd.Timestamp(day)-pd.Timedelta(days=180)).date())+'~'+day,sortName='time',sortType='desc',isHLtitle='true')
        results=[];seen=set()
        try:
            for page in range(1,11):
                params['pageNum']=page
                obj=post(output/'queries'/f'{code}_{day}_{page}.json',API,params)
                rows=obj.get('announcements') or []
                ids=[str(n['announcementId']) for n in rows]
                if len(rows)>30 or len(set(ids))!=len(ids) or set(ids)&seen:raise ValueError('CNINFO repeated or invalid page')
                seen.update(ids)
                for n in rows:
                    if n['secCode']!=code:raise ValueError('CNINFO issuer mismatch')
                    date=str(pd.Timestamp(n['announcementTime'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date())
                    if not params['seDate'][:10]<=date<=day:raise ValueError('CNINFO historical boundary mismatch')
                    title=n['announcementTitle']
                    selected=(('实施' in title and any(v in title for v in ['股权','分红','转增','分配','分派','利润'])) or
                        any(v in title for v in ['除权','恢复上市','重新上市','终止上市','出资人','配售结果','配股发行结果','股份变动','缩股','补偿','股权分置改革说明书','定向回购股份注销']))
                    if not selected or '取消' in title:continue
                    results.append(dict(instrument_id=row.instrument_id,trade_date=day,code=code,
                        article_code='CNI'+str(n['announcementId']),notice_date=date,title=title,
                        pdf_url='https://static.cninfo.com.cn/'+n['adjunctUrl'].lstrip('/'),org_id=n.get('orgId'),
                        query_sha256=digest(output/'queries'/f'{code}_{day}_{page}.json')))
                if not obj.get('hasMore'):break
            else:raise ValueError('CNINFO pagination limit reached')
            return results,dict(instrument_id=row.instrument_id,trade_date=day,status='CAPTURED',selected=len(results))
        except Exception as e:return [],dict(instrument_id=row.instrument_id,trade_date=day,status='FAILED',error=type(e).__name__+': '+str(e)[:180])
    notices=[];receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(rows,receipt) in enumerate(pool.map(one,targets.itertuples(index=False))):
            notices.extend(rows);receipts.append(receipt)
            if i%40==0:print('CNINFO bounded issuer queries',i+1,'/',len(targets),flush=True)
    pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    notices=pd.DataFrame(notices);notices.to_csv(output/'notices.csv',index=False)
    def document(row):
        pdf=output/'pdf'/f'{row.article_code}.pdf';text=output/'text'/f'{row.article_code}.txt'
        try:
            body=build_opener(ProxyHandler({})).open(Request(row.pdf_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            if not body.startswith(b'%PDF'):raise ValueError('Not an issuer PDF')
            pdf.write_bytes(body)
            p=subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
            if b'Missing language pack' in p.stderr:raise ValueError('Incomplete PDF CJK mappings')
            return dict(article_code=row.article_code,status='CAPTURED',pdf_url=row.pdf_url,pdf_sha256=digest(pdf),text_sha256=digest(text))
        except Exception as e:return dict(article_code=row.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:180])
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,receipt in enumerate(pool.map(document,notices.drop_duplicates('article_code').itertuples(index=False))):
            receipts.append(receipt)
            if i%100==0:print('CNINFO original PDFs',i+1,'/',notices.article_code.nunique(),flush=True)
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='pre2025_primary_corporate_events_only',new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('CNINFO source collection complete; no automatic event admission',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--identity-cache',type=Path)
    a=p.parse_args();collect(a.audit,a.output,a.identity_cache)
