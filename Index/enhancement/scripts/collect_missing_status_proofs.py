"""Collect independent issuer notices for unproved historical risk-status changes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request, build_opener, ProxyHandler

import pandas as pd

from index_build.sources import digest
from collect_full_history_evidence import capture, write


def run(audit,output,targets=None,authorization=None,known_sources=()):
    if output.exists(): raise ValueError('Use a new immutable source directory')
    output.mkdir(parents=True)
    for name in ['quotes', 'queries', 'pdf', 'text']:(output/name).mkdir()
    if targets:
        f=pd.read_csv(targets)
    else:
        decisions=pd.read_csv(audit/'transition_decisions.csv')
        f=decisions.loc[decisions.status.ne('CONTEMPORANEOUSLY_CORROBORATED')].copy()
    if not f.trade_date.lt('2025-01-01').all():
        if not authorization or json.loads(authorization.read_text())['scope']!='isolated_data_quality_only':raise ValueError('Reserved quality authorization required')
        if not f.trade_date.lt('2027-01-01').all():raise ValueError('Authorized event boundary exceeded')
    f.to_csv(output/'targets.csv',index=False)
    write(output/'plan.json',dict(scope='pre2025_missing_status_proofs_only',events=len(f),new_fits=0,new_backtests=0))
    def query(row):
        code=row.instrument_id[3:];day=row.trade_date
        params=dict(sr=-1,page_size=100,page_index=1,ann_type='A',client_source='web',stock_list=code,
                    begin_time=getattr(row,'begin_time',str((pd.Timestamp(day)-pd.Timedelta(days=60)).date())),end_time=day)
        selected=[]
        try:
            for page in range(1,37):
                params['page_index']=page
                obj,_=capture(output/'queries'/f'{code}_{day}_{page}.json','https://np-anotice-stock.eastmoney.com/api/security/ann',params)
                if obj.get('success') not in [True,1]:raise ValueError('Announcement query failed')
                data=obj.get('data',{});notices=data.get('list',[])
                for n in notices:
                    title=n['title'];date=n['notice_date'][:10]
                    if not params['begin_time']<=date<=day:raise ValueError('Out of bounds issuer date')
                    if not any(x in title for x in ['风险警示','特别处理','恢复上市','退市整理','终止上市','摘牌','变更证券简称','变更股票简称','退市风险','风险警票','停牌','复牌','恢复交易','恢复正常交易','法院裁定受理','主要银行账户']):continue
                    codes={c.get('stock_code') for c in n.get('codes',[])}
                    if code not in codes:raise ValueError('Issuer code mismatch in notice metadata')
                    selected.append(dict(instrument_id=row.instrument_id,trade_date=day,article_code=n['art_code'],
                                         notice_date=date,title=title))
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
    known=set()
    for root in known_sources:
        d=pd.read_csv(root/'document_receipts.csv');known.update(d.loc[d.status.eq('CAPTURED'),'article_code'])
    unique=notices.loc[~notices.article_code.isin(known)].drop_duplicates('article_code')
    def document(row):
        pdf=output/'pdf'/f'{row.article_code}.pdf';txt=output/'text'/f'{row.article_code}.txt'
        url=f'https://pdf.dfcfw.com/pdf/H2_{row.article_code}_1.pdf'
        try:
            body=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            if not body.startswith(b'%PDF'):raise ValueError('Not PDF')
            pdf.write_bytes(body);process=subprocess.run(['pdftotext','-layout',str(pdf),str(txt)],check=True,capture_output=True)
            if b'Missing language pack' in process.stderr:raise ValueError('Incomplete CJK mapping')
            return dict(article_code=row.article_code,status='CAPTURED',pdf_url=url,pdf_sha256=digest(pdf),text_sha256=digest(txt),characters=len(txt.read_text()))
        except Exception as e:return dict(article_code=row.article_code,status='FAILED',error=str(e)[:180])
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(document,unique.itertuples(index=False))):
            receipts.append(r)
            if i%100==0:print('Remaining issuer documents',i+1,'/',len(unique),flush=True)
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='isolated_historical_status_primary_sources',new_fits=0,new_backtests=0,
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Remaining source collection complete; no event admitted automatically',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--targets',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--known-source',type=Path,action='append',default=[])
    a=p.parse_args();run(a.audit,a.output,a.targets,a.authorization,a.known_source)
