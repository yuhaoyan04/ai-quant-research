"""Check Shenzhen exchange originals and explicit updates around disputed dates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest

API='https://www.szse.cn/api/disc/announcement/annList'


def run(audit,output):
    if output.exists():raise ValueError('Use a fresh exchange version archive')
    output.mkdir(parents=True)
    for name in ['queries','original','text']:(output/name).mkdir()
    cases=pd.read_csv(audit/'cases_requiring_review.csv');cases=cases.loc[cases.instrument_id.str.startswith('sz.')&cases.declared_effective_date.lt('2025-01-01')]
    notices=[];receipts=[]
    for c in cases.itertuples(index=False):
        start=str((pd.Timestamp(c.latest_controlling_notice_date)-pd.Timedelta(days=2)).date());end=str((pd.Timestamp(c.latest_controlling_notice_date)+pd.Timedelta(days=7)).date())
        if end>='2025-01-01':end='2024-12-31'
        params=dict(seDate=[start,end],stock=[c.instrument_id[3:]],channelCode=['listedNotice_disc'],pageSize=30,pageNum=1)
        seen=set();total=None
        try:
            for page in range(1,21):
                params['pageNum']=page;path=output/'queries'/f'{c.instrument_id}_{c.declared_effective_date}_{page}.json'
                body=build_opener(ProxyHandler({})).open(Request(API,data=json.dumps(params).encode(),headers={'Content-Type':'application/json','User-Agent':'Mozilla/5.0','Referer':'https://www.szse.cn/disclosure/listed/notice/index.html'}),timeout=25).read();path.write_bytes(body);o=json.loads(body)
                records=o.get('data') or [];count=int(o['announceCount']);ids=[str(r['annId']) for r in records]
                if total is None:total=count
                if count!=total or len(ids)!=len(set(ids)) or seen.intersection(ids):raise ValueError('Unstable exchange pagination')
                seen.update(ids)
                for r in records:
                    if c.instrument_id[3:] not in r['secCode']:raise ValueError('Exchange issuer mismatch')
                    day=r['publishTime'][:10]
                    if not start<=day<=end:raise ValueError('Exchange date mismatch')
                    if not any(v in r['title'] for v in ['风险警示','特别处理','更正','修订','取消']):continue
                    notices.append(dict(instrument_id=c.instrument_id,article_code='CNI'+str(r['annId']),notice_date=day,title=r['title'],document_url='https://disc.static.szse.cn'+r['attachPath'],query_sha256=digest(path),source_grade='official_exchange_issuer_original',disputed_date=c.declared_effective_date))
                if len(seen)>=total:break
                if not records:raise ValueError('Incomplete exchange result')
            else:raise ValueError('Exchange pagination limit')
            if len(seen)!=total:raise ValueError('Exchange count mismatch')
            receipts.append(dict(instrument_id=c.instrument_id,disputed_date=c.declared_effective_date,status='CAPTURED',announcements=len(seen),empty_result_is_not_event_absence_proof=True))
        except Exception as e:receipts.append(dict(instrument_id=c.instrument_id,disputed_date=c.declared_effective_date,status='FAILED',error=type(e).__name__+': '+str(e)[:160]))
    f=pd.DataFrame(notices).drop_duplicates(['instrument_id','article_code']);f.to_csv(output/'notices.csv',index=False);pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    def one(r):
        try:
            b=build_opener(ProxyHandler({})).open(Request(r.document_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            if not b.startswith(b'%PDF'):raise ValueError('Exchange attachment is not a PDF')
            original=output/'original'/f'{r.article_code}.bin';text=output/'text'/f'{r.article_code}.txt';original.write_bytes(b)
            p=subprocess.run(['pdftotext','-layout',str(original),str(text)],capture_output=True,check=True)
            if b'Missing language pack' in p.stderr:raise ValueError('CJK mapping missing')
            return dict(article_code=r.article_code,status='CAPTURED',document_path=str(original.relative_to(output)),document_format='PDF',document_url=r.document_url,document_sha256=digest(original),text_sha256=digest(text),pdf_url=r.document_url,pdf_sha256=digest(original))
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:160])
    with ThreadPoolExecutor(max_workers=3) as pool:docs=list(pool.map(one,f.drop_duplicates('article_code').itertuples(index=False)))
    pd.DataFrame(docs).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(disputed_cases=len(cases),queries=receipts,selected_documents=len(docs),new_fits=0,new_backtests=0,original_pit_receipt_proved=False))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),source_audit_manifest_sha256=digest(audit/'manifest.json'),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Exchange status-version originals captured',len(docs),'documents',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['audit','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.output)
