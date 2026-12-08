"""Capture bounded gap notices without losing good PDFs when one attachment fails."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from collect_full_history_evidence import capture,write
from index_build.sources import digest
from index_paths import WORKSPACE


def run(audit,authorization,output):
    if output.exists():raise ValueError('Use a fresh gap notice source directory')
    if json.loads(authorization.read_text())['scope']!='isolated_data_quality_only':raise ValueError('Missing isolated data QA authorization')
    output.mkdir(parents=True)
    for n in ['queries','pdf','text']:(output/n).mkdir()
    gaps=pd.concat([pd.read_csv(audit/f'raw-{y}-internal-gaps.csv') for y in [2025,2026]])
    c=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open']);days=pd.Index(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    def query(r):
        at=days.get_loc(r.trade_date);first=days[at-int(r.missing_sessions)];begin=str((pd.Timestamp(first)-pd.Timedelta(days=45)).date());code=r.instrument_id[3:]
        params=dict(sr=-1,page_size=100,page_index=1,ann_type='A',client_source='web',stock_list=code,begin_time=begin,end_time=r.trade_date)
        selected=[];seen=set();count=None
        try:
            for page in range(1,15):
                params['page_index']=page;path=output/'queries'/f'{code}_{r.trade_date}_{page}.json';obj,_=capture(path,'https://np-anotice-stock.eastmoney.com/api/security/ann',params)
                if obj.get('success') not in [1,True]:raise ValueError('Unsuccessful announcement query')
                data=obj['data'];rows=data.get('list',[]);ids=[x['art_code'] for x in rows]
                if len(set(ids))!=len(ids) or set(ids)&seen:raise ValueError('Repeated announcement page')
                seen.update(ids);count=data['total_hits']
                for n in rows:
                    date=n['notice_date'][:10]
                    if not begin<=date<=r.trade_date:raise ValueError('Out-of-bounds announcement')
                    if not any(v in n['title'] for v in ['停牌','复牌','风险警示','终止上市']):continue
                    if code not in {v['stock_code'] for v in n['codes']}:raise ValueError('Issuer identity mismatch')
                    selected.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,first_missing=first,missing_sessions=int(r.missing_sessions),
                        notice_date=date,article_code=n['art_code'],title=n['title'],query_sha256=digest(path)))
                if len(seen)>=count:break
                if len(rows)<100:raise ValueError('Truncated announcement census')
            else:raise ValueError('Pagination limit')
            if len(seen)!=count:raise ValueError('Announcement total changed')
            return selected,dict(instrument_id=r.instrument_id,trade_date=r.trade_date,status='CAPTURED',total_announcements=count,selected=len(selected))
        except Exception as e:return selected,dict(instrument_id=r.instrument_id,trade_date=r.trade_date,status='FAILED',error=type(e).__name__+': '+str(e)[:120])
    notices=[];queries=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,q in pool.map(query,gaps.itertuples(index=False)):notices.extend(n);queries.append(q)
    notices=pd.DataFrame(notices);notices.to_csv(output/'notices.csv',index=False);pd.DataFrame(queries).to_csv(output/'query_receipts.csv',index=False)
    def document(r):
        url=f'https://pdf.dfcfw.com/pdf/H2_{r.article_code}_1.pdf'
        try:
            b=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read()
            if not b.startswith(b'%PDF'):raise ValueError('Attachment is not a primary PDF')
            pdf=output/'pdf'/f'{r.article_code}.pdf';txt=output/'text'/f'{r.article_code}.txt';pdf.write_bytes(b)
            result=subprocess.run(['pdftotext','-layout',str(pdf),str(txt)],check=True,capture_output=True)
            if b'Missing language pack' in result.stderr:raise ValueError('CJK mappings absent')
            return dict(article_code=r.article_code,status='CAPTURED',pdf_url=url,pdf_sha256=digest(pdf),text_sha256=digest(txt))
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',pdf_url=url,error=type(e).__name__+': '+str(e)[:130])
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(document,notices.drop_duplicates('article_code').itertuples(index=False)))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='isolated_reserved_gap_issuer_announcements_only',authorization_sha256=digest(authorization),new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Gap queries',pd.DataFrame(queries).status.value_counts().to_dict(),'original attachments',pd.DataFrame(receipts).status.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','authorization','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.authorization,a.output)
