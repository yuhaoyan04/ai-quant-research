"""Requery remaining ST cases with broader titles and real attachment formats."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from collect_cninfo_history_proofs import post,API
from collect_full_history_evidence import write
from index_build.announcement_text import announcement_html_text
from index_build.sources import digest
from audit_full_history import validate_files


def run(audit,terminal,identity,known_sources,output):
    if output.exists():raise ValueError('Use a new immutable remaining-status source version')
    for p in [audit,terminal]:validate_files(p)
    output.mkdir(parents=True)
    for n in ['queries','original','text']:(output/n).mkdir()
    f=pd.read_csv(audit/'transition_decisions.csv');f=f.loc[f.status.ne('CONTEMPORANEOUSLY_CORROBORATED')]
    t=pd.read_csv(terminal/'terminal_status_certificates.csv');f=f.loc[~pd.MultiIndex.from_frame(f[['instrument_id','trade_date']]).isin(pd.MultiIndex.from_frame(t[['instrument_id','trade_date']]))]
    if not f.trade_date.lt('2025-01-01').all():raise ValueError('Pre2025 ST repair scope only')
    f.to_csv(output/'targets.csv',index=False);known=set()
    for root in known_sources:
        d=pd.read_csv(root/'document_receipts.csv');known.update(d.loc[d.status.eq('CAPTURED'),'article_code'])
    def query(r):
        code=r.instrument_id[3:];day=r.trade_date;path=identity/'identities'/f'{code}.json';org=None
        if path.exists():
            matches=[v['orgId'] for v in json.loads(path.read_text()) if v.get('code')==code and v.get('category')=='A股']
            if len(set(matches))==1:org=matches[0]
        org=org or ('gssh0' if r.instrument_id.startswith('sh.') else 'gssz0')+code
        params=dict(pageNum=1,pageSize=30,column='sse' if r.instrument_id.startswith('sh.') else 'szse',tabName='fulltext',plate='sh' if r.instrument_id.startswith('sh.') else 'sz',stock=code+','+org,searchkey='',secid='',category='',trade='',seDate=str((pd.Timestamp(day)-pd.Timedelta(days=60)).date())+'~'+day,sortName='time',sortType='desc',isHLtitle='true')
        result=[];seen=set()
        try:
            for page in range(1,12):
                params['pageNum']=page;file=output/'queries'/f'{code}_{day}_{page}.json';o=post(file,API,params);rows=o.get('announcements') or [];ids=[str(v['announcementId']) for v in rows]
                if len(rows)>30 or len(set(ids))!=len(ids) or seen.intersection(ids):raise ValueError('Repeated or invalid original announcement page')
                seen.update(ids)
                for n in rows:
                    date=str(pd.Timestamp(n['announcementTime'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date())
                    if n['secCode']!=code or not params['seDate'][:10]<=date<=day:raise ValueError('Issuer or publication-date mismatch')
                    title=n['announcementTitle']
                    if any(v in title for v in ['年度报告','季度报告','半年度报告','审计报告','财务决算','日常关联交易','股权激励','法律意见','独立董事意见']):continue
                    result.append(dict(instrument_id=r.instrument_id,trade_date=day,article_code='CNI'+str(n['announcementId']),notice_date=date,title=title,document_url='https://static.cninfo.com.cn/'+n['adjunctUrl'].lstrip('/'),org_id=n['orgId'],query_sha256=digest(file)))
                if not o.get('hasMore'):break
            else:raise ValueError('Pagination limit')
            return result,dict(instrument_id=r.instrument_id,trade_date=day,status='CAPTURED',announcements=len(seen),selected=len(result))
        except Exception as e:return result,dict(instrument_id=r.instrument_id,trade_date=day,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    notices=[];queries=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,q in pool.map(query,f.itertuples(index=False)):
            notices.extend(n);queries.append(q);print('Remaining issuer query',q['instrument_id'],q['trade_date'],q['status'],flush=True)
    n=pd.DataFrame(notices);n.to_csv(output/'notices.csv',index=False);pd.DataFrame(queries).to_csv(output/'query_receipts.csv',index=False)
    def document(r):
        try:
            b=build_opener(ProxyHandler({})).open(Request(r.document_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read();original=output/'original'/f'{r.article_code}.bin';txt=output/'text'/f'{r.article_code}.txt';original.write_bytes(b)
            if b.startswith(b'%PDF'):
                fmt='PDF';p=subprocess.run(['pdftotext','-layout',str(original),str(txt)],check=True,capture_output=True)
                if b'Missing language pack' in p.stderr:raise ValueError('CJK mappings absent')
            else:
                if b.lstrip().startswith(b'<'):fmt='HTML';content=announcement_html_text(b)
                else:
                    fmt='TEXT'
                    for encoding in ['utf-8-sig','gb18030']:
                        try:content=b.decode(encoding);break
                        except UnicodeDecodeError:continue
                    else:raise ValueError('Unsupported original announcement encoding')
                if len(content)<60 or not any(v in content for v in ['公告','证券','董事会','股票']):raise ValueError('Not an original issuer document')
                txt.write_text(content)
            return dict(article_code=r.article_code,status='CAPTURED',document_format=fmt,document_path=str(original.relative_to(output)),document_sha256=digest(original),document_url=r.document_url,
                pdf_url=r.document_url if fmt=='PDF' else None,pdf_sha256=digest(original) if fmt=='PDF' else None,text_sha256=digest(txt))
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    new=n.loc[~n.article_code.isin(known)].drop_duplicates('article_code');results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,r in enumerate(pool.map(document,new.itertuples(index=False))):
            results.append(r)
            if i%25==0:print('Additional original status documents',i+1,'/',len(new),flush=True)
    pd.DataFrame(results).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='remaining_pre2025_status_documents_broad_titles_and_original_formats',new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),source_manifests={str(p):digest(p/'manifest.json') for p in [audit,terminal,*known_sources]},
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Broader status source collection complete',len(results),'documents',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','terminal','identity','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--known-source',type=Path,action='append',default=[])
    a=p.parse_args();run(a.audit,a.terminal,a.identity,a.known_source,a.output)
