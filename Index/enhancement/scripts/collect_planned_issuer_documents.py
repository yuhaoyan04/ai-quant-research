"""Collect bounded, explicitly planned issuer documents for historical fact checks."""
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


def run(plan,identity,output):
    config=json.loads(plan.read_text())
    if output.exists():raise ValueError('Use a fresh issuer-source archive')
    if config['scope']!='pre2025_historical_fact_checks_only':raise ValueError('Unexpected scope')
    output.mkdir(parents=True)
    for folder in ['queries','original','text']:(output/folder).mkdir()
    notices=[];receipts=[]
    for job in config['jobs']:
        code=job['instrument_id'];symbol=code[3:]
        if not job['end']<'2025-01-01':raise ValueError('Reserved data forbidden')
        identities=json.loads((identity/'identities'/f'{symbol}.json').read_text())
        orgs={r['orgId'] for r in identities if r.get('code')==symbol and r.get('category')=='A股'}
        if len(orgs)!=1:raise ValueError('Ambiguous issuer identity')
        params=dict(pageNum=1,pageSize=30,column='sse' if code.startswith('sh.') else 'szse',tabName='fulltext',plate=code[:2],stock=symbol+','+orgs.pop(),searchkey='',secid='',category='',trade='',seDate=job['start']+'~'+job['end'],sortName='time',sortType='desc',isHLtitle='true')
        seen=set();selected=0
        for page in range(1,31):
            params['pageNum']=page;file=output/'queries'/f'{symbol}_{job["start"]}_{page}.json';data=post(file,API,params)
            rows=data.get('announcements') or [];ids=[str(r['announcementId']) for r in rows]
            if len(rows)>30 or len(ids)!=len(set(ids)) or seen.intersection(ids):raise ValueError('Invalid census page')
            seen.update(ids)
            for row in rows:
                day=str(pd.Timestamp(row['announcementTime'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date())
                if row['secCode']!=symbol or not job['start']<=day<=job['end']:raise ValueError('Date or issuer mismatch')
                if job.get('title_any') and not any(s in row['announcementTitle'] for s in job['title_any']):continue
                selected+=1;notices.append(dict(instrument_id=code,article_code='CNI'+str(row['announcementId']),notice_date=day,title=row['announcementTitle'],document_url='https://static.cninfo.com.cn/'+row['adjunctUrl'].lstrip('/'),evidence_role=job['role'],query_sha256=digest(file)))
            if not data.get('hasMore'):break
        else:raise ValueError('Incomplete bounded issuer census')
        receipts.append(dict(instrument_id=code,start=job['start'],end=job['end'],announcements=len(seen),selected=selected))
    f=pd.DataFrame(notices).drop_duplicates(['instrument_id','article_code']);f.to_csv(output/'notices.csv',index=False)
    pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    def document(r):
        try:
            body=build_opener(ProxyHandler({})).open(Request(r.document_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            original=output/'original'/f'{r.article_code}.bin';text=output/'text'/f'{r.article_code}.txt';original.write_bytes(body)
            if body.startswith(b'%PDF'):
                fmt='PDF';p=subprocess.run(['pdftotext','-layout',str(original),str(text)],check=True,capture_output=True)
                if b'Missing language pack' in p.stderr:raise ValueError('CJK mapping absent')
            elif body.lstrip().startswith(b'<'):
                fmt='HTML';text.write_text(announcement_html_text(body))
            else:
                fmt='TEXT'
                for encoding in ['utf-8-sig','gb18030']:
                    try:content=body.decode(encoding);break
                    except UnicodeDecodeError:continue
                else:raise ValueError('Unknown original encoding')
                text.write_text(content)
            if len(text.read_text())<50:raise ValueError('Empty issuer document')
            return dict(article_code=r.article_code,status='CAPTURED',document_format=fmt,document_path=str(original.relative_to(output)),document_url=r.document_url,document_sha256=digest(original),text_sha256=digest(text),pdf_url=r.document_url if fmt=='PDF' else None,pdf_sha256=digest(original) if fmt=='PDF' else None)
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=3) as pool:docs=list(pool.map(document,f.drop_duplicates('article_code').itertuples(index=False)))
    pd.DataFrame(docs).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope=config['scope'],plan_sha256=digest(plan),source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0,financial_pit_admission=False,files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Historical issuer originals captured',pd.DataFrame(docs).status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','identity','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.plan,a.identity,a.output)
