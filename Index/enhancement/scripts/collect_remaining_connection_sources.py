"""Bounded quote and issuer-document collection for every remaining pre-2025 link."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request, build_opener, ProxyHandler

import pandas as pd

from index_build.sources import digest
from collect_full_history_evidence import capture, write


def run(audit, output):
    if output.exists(): raise ValueError('Use a new immutable source directory')
    output.mkdir(parents=True)
    for name in ['quotes', 'queries', 'pdf', 'text']:(output/name).mkdir()
    f=pd.read_csv(audit/'unresolved_reference_rows.csv')
    if not f.trade_date.lt('2025-01-01').all():raise ValueError('Reserved observations forbidden')
    jobs=[(code,part.previous_date.min(),part.trade_date.max()) for code,part in f.groupby('instrument_id')]
    write(output/'plan.json',dict(scope='remaining_connection_data_only',quote_jobs=jobs,issuer_events=len(f),new_fits=0,new_backtests=0))
    def quote(job):
        code,start,end=job
        params=dict(code='cn_'+code[3:],start=start.replace('-',''),end=end.replace('-',''),stat=1,order='D',period='d',rt='json')
        try:
            obj,info=capture(output/'quotes'/f'{code}.json','https://q.stock.sohu.com/hisHq',params)
            if not isinstance(obj,list) or len(obj)!=1 or obj[0].get('status')!=0 or not obj[0].get('hq'):raise ValueError('No bounded history')
            if not all(start<=r[0]<=end for r in obj[0]['hq']):raise ValueError('Unbounded quote response')
            return dict(instrument_id=code,status='CAPTURED',rows=len(obj[0]['hq']),sha256=info['sha256'])
        except Exception as e:return dict(instrument_id=code,status='FAILED',error=str(e)[:180])
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts=[]
        for i,r in enumerate(pool.map(quote,jobs)):
            receipts.append(r)
            if i%25==0:print('Remaining bounded quotes',i+1,'/',len(jobs),flush=True)
    pd.DataFrame(receipts).to_csv(output/'quote_receipts.csv',index=False)
    def query(row):
        code=row.instrument_id[3:];day=row.trade_date
        params=dict(sr=-1,page_size=100,page_index=1,ann_type='A',client_source='web',stock_list=code,
                    begin_time=str((pd.Timestamp(day)-pd.Timedelta(days=90)).date()),end_time=day)
        selected=[]
        try:
            for page in range(1,7):
                params['page_index']=page
                obj,_=capture(output/'queries'/f'{code}_{day}_{page}.json','https://np-anotice-stock.eastmoney.com/api/security/ann',params)
                if obj.get('success') not in [True,1]:raise ValueError('Announcement query failed')
                data=obj.get('data',{});notices=data.get('list',[])
                for n in notices:
                    title=n['title'];date=n['notice_date'][:10]
                    if not params['begin_time']<=date<=day:raise ValueError('Out of bounds issuer date')
                    implementation='实施' in title and any(x in title for x in ['分配','分派','分红','转增','股权分置','改革','派息','股息','减资'])
                    special=any(x in title for x in ['恢复上市','恢复交易','股票复牌','重新上市','吸收合并','换股','配股','配售结果','除权','出资人','重整','减资','开盘参考价','更正公告','补充说明公告'])
                    if not (implementation or special):continue
                    selected.append(dict(instrument_id=row.instrument_id,trade_date=day,article_code=n['art_code'],
                                         notice_date=date,title=title,cancelled_original_retained='取消' in title,
                                         automatic_reference_admission=False))
                if len(notices)<100:break
            else:raise ValueError('Announcement pagination limit reached')
            return selected,dict(instrument_id=row.instrument_id,trade_date=day,status='CAPTURED',selected=len(selected))
        except Exception as e:return [],dict(instrument_id=row.instrument_id,trade_date=day,status='FAILED',error=str(e)[:180])
    notices=[];receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(rows,receipt) in enumerate(pool.map(query,f.itertuples(index=False))):
            notices.extend(rows);receipts.append(receipt)
            if i%50==0:print('Remaining issuer queries',i+1,'/',len(f),flush=True)
    pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    notices=pd.DataFrame(notices);notices.to_csv(output/'notices.csv',index=False)
    unique=notices.drop_duplicates('article_code')
    def document(row):
        pdf=output/'pdf'/f'{row.article_code}.pdf';txt=output/'text'/f'{row.article_code}.txt'
        url=f'https://pdf.dfcfw.com/pdf/H2_{row.article_code}_1.pdf'
        try:
            body=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            if not body.startswith(b'%PDF'):raise ValueError('Not PDF')
            pdf.write_bytes(body);subprocess.run(['pdftotext','-layout',str(pdf),str(txt)],check=True,capture_output=True)
            return dict(article_code=row.article_code,status='CAPTURED',pdf_url=url,pdf_sha256=digest(pdf),text_sha256=digest(txt),characters=len(txt.read_text()))
        except Exception as e:return dict(article_code=row.article_code,status='FAILED',error=str(e)[:180])
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(document,unique.itertuples(index=False))):
            receipts.append(r)
            if i%100==0:print('Remaining issuer documents',i+1,'/',len(unique),flush=True)
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='pre2025_remaining_connection_sources_only',new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Remaining source collection complete; no event admitted automatically',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.output)
