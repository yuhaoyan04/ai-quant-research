"""Collect issuer annual records to cross-check ambiguous historical status dates.

Later reports can corroborate a past administrative fact; they are never
admitted as contemporaneous financial features or original receipt evidence.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from collect_cninfo_history_proofs import post,API
from collect_full_history_evidence import write
from index_build.sources import digest

JOBS=[('sh.600800',2006),('sh.600757',2007),('sz.000820',2006),('sz.000965',2008)]


def run(identity,output):
    if output.exists():raise ValueError('Use a fresh retrospective issuer-report archive')
    output.mkdir(parents=True)
    for n in ['queries','original','text']:(output/n).mkdir()
    def query(job):
        code,year=job;symbol=code[3:];ids=json.loads((identity/'identities'/f'{symbol}.json').read_text());org=next(r['orgId'] for r in ids if r.get('code')==symbol)
        params=dict(pageNum=1,pageSize=30,column='sse' if code.startswith('sh.') else 'szse',tabName='fulltext',plate='sh' if code.startswith('sh.') else 'sz',stock=symbol+','+org,searchkey='',secid='',category='',trade='',seDate=f'{year+1}-01-01~{year+1}-06-30',sortName='time',sortType='desc',isHLtitle='true')
        result=[];seen=set()
        try:
            for page in range(1,16):
                params['pageNum']=page;path=output/'queries'/f'{symbol}_{page}.json';o=post(path,API,params);ann=o.get('announcements') or [];numbers=[str(n['announcementId']) for n in ann]
                if len(ann)>30 or seen.intersection(numbers):raise ValueError('Repeated annual-report census page')
                seen.update(numbers)
                for n in ann:
                    if n['secCode']!=symbol:raise ValueError('Report issuer mismatch')
                    title=n['announcementTitle'];day=str(pd.Timestamp(n['announcementTime'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date())
                    if str(year) not in title or '年度报告' not in title or any(v in title for v in ['摘要','补充','审计','更正','英文']):continue
                    result.append(dict(instrument_id=code,financial_year=year,article_code='CNI'+str(n['announcementId']),notice_date=day,title=title,document_url='https://static.cninfo.com.cn/'+n['adjunctUrl'].lstrip('/'),evidence_role='retrospective_status_confirmation_only',financial_feature_pit_admission=False))
                if not o.get('hasMore'):break
            else:raise ValueError('Annual-report census pagination limit')
            return result,dict(instrument_id=code,year=year,status='CAPTURED',selected=len(result))
        except Exception as e:return result,dict(instrument_id=code,year=year,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    notices=[];queries=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,q in pool.map(query,JOBS):notices.extend(n);queries.append(q)
    n=pd.DataFrame(notices);n.to_csv(output/'notices.csv',index=False);pd.DataFrame(queries).to_csv(output/'query_receipts.csv',index=False)
    def document(r):
        try:
            b=build_opener(ProxyHandler({})).open(Request(r.document_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30).read()
            if not b.startswith(b'%PDF'):raise ValueError('Issuer annual attachment is not PDF')
            original=output/'original'/f'{r.article_code}.bin';txt=output/'text'/f'{r.article_code}.txt';original.write_bytes(b);p=subprocess.run(['pdftotext','-layout',str(original),str(txt)],check=True,capture_output=True)
            if b'Missing language pack' in p.stderr:raise ValueError('CJK mapping absent')
            return dict(article_code=r.article_code,status='CAPTURED',document_path=str(original.relative_to(output)),document_format='PDF',document_url=r.document_url,document_sha256=digest(original),pdf_url=r.document_url,pdf_sha256=digest(original),text_sha256=digest(txt))
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(document,n.drop_duplicates('article_code').itertuples(index=False)))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='retrospective_pre2025_issuer_status_cross_checks_only',no_financial_feature_admission=True,new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Retrospective issuer reports',len(receipts),'queries',queries,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['identity','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.identity,a.output)
