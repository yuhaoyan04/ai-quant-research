"""Archive issuer distribution implementation notices, never infer missing terms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from collect_full_history_evidence import capture,write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.sources import digest


def run(inventory,crosswalk,authorization,output,include_shsz=False):
    if output.exists():raise ValueError('Use a fresh implementation-notice source')
    f=pd.read_csv(inventory);a=json.loads(authorization.read_text())
    authorized_quality_historical_rows('{"rows":[]}',['rows'],f.trade_date.min(),f.trade_date.max(),a)
    b=f.copy() if include_shsz else f.loc[f.instrument_id.str.startswith('bj.')].copy()
    b['year']=b.trade_date.str[:4]
    pairs=pd.read_csv(crosswalk,dtype=str);old=dict(zip(pairs.new_code,pairs.old_code))
    jobs=b[['instrument_id','year']].drop_duplicates().sort_values(['instrument_id','year']).to_dict('records')
    output.mkdir(parents=True)
    for k in ['queries','pdf','text']:(output/k).mkdir()
    write(output/'plan.json',dict(scope='isolated_issuer_company_action_originals_only',jobs=jobs,include_shsz=include_shsz,
        authorization_sha256=digest(authorization),crosswalk_sha256=digest(crosswalk),inventory_sha256=digest(inventory),
        source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    def one(job):
        code=job['instrument_id'][3:];year=job['year'];start=year+'-01-01';end=min(year+'-12-31',f.trade_date.max())
        allowed={code,old.get(code,code)};records=[];seen=set();total=None
        try:
            for page in range(1,25):
                params=dict(sr=-1,page_size=100,page_index=page,ann_type='A',client_source='web',stock_list=code,begin_time=start,end_time=end)
                obj,info=capture(output/'queries'/f'{code}_{year}_{page}.json','https://np-anotice-stock.eastmoney.com/api/security/ann',params)
                if obj.get('success') not in [True,1]:raise ValueError('Announcement query failed')
                data=obj.get('data',{});items=data.get('list',[]);expected=int(data.get('total_hits',0))
                if total is not None and total!=expected:raise ValueError('Announcement pagination total changed')
                total=expected
                for n in items:
                    if n['art_code'] in seen:raise ValueError('Duplicate announcement across pages')
                    seen.add(n['art_code']);day=n['notice_date'][:10];title=n['title']
                    if not start<=day<=end:raise ValueError('Out-of-bound announcement date')
                    terms=['权益分派实施','权益分配实施','分红派息实施','利润分配实施']
                    if include_shsz:terms+=['重整','转增','出资人','配股','新增股份上市']
                    if not any(k in title for k in terms):continue
                    if not allowed.intersection(str(v['stock_code']) for v in n.get('codes',[])):raise ValueError('Announcement identity mismatch')
                    records.append(dict(**job,notice_date=day,title=title,article_code=n['art_code'],query_sha256=info['sha256']))
                if len(seen)>=total:break
                if not items:raise ValueError('Truncated announcement pagination')
            else:raise ValueError('Announcement pagination bound exceeded')
            if len(seen)!=total:raise ValueError('Announcement count mismatch')
            return records,dict(**job,status='CAPTURED',all_notices=total,implementation_notices=len(records))
        except Exception as e:return [],dict(**job,status='FAILED',error=type(e).__name__+': '+str(e)[:180])
    records=[];receipts=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(rows,r) in enumerate(pool.map(one,jobs),1):
            records.extend(rows);receipts.append(r)
            if i%25==0 or i==len(jobs):print('Issuer distribution queries',i,'/',len(jobs),flush=True)
    pd.DataFrame(records).to_csv(output/'notices.csv',index=False);pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    def document(n):
        article=n['article_code'];url=f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf'
        pdf=output/'pdf'/f'{article}.pdf';txt=output/'text'/f'{article}.txt'
        try:
            body=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30).read()
            if not body.startswith(b'%PDF'):raise ValueError('Original is not PDF')
            pdf.write_bytes(body);r=subprocess.run(['pdftotext','-layout',str(pdf),str(txt)],capture_output=True,check=True)
            if b'Missing language pack' in r.stderr:raise ValueError('Missing PDF CJK mapping')
            return dict(article_code=article,status='CAPTURED',document_url=url,document_sha256=digest(pdf),text_sha256=digest(txt),characters=len(txt.read_text()))
        except Exception as e:return dict(article_code=article,status='FAILED',error=type(e).__name__+': '+str(e)[:180])
    documents=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        unique={r['article_code']:r for r in records}
        for i,r in enumerate(pool.map(document,unique.values()),1):
            documents.append(r)
            if i%50==0 or i==len(unique):print('Issuer distribution originals',i,'/',len(unique),flush=True)
    q=pd.DataFrame(receipts);d=pd.DataFrame(documents);d.to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='issuer_company_action_originals_only',include_shsz=include_shsz,jobs=len(jobs),query_statuses=q.status.value_counts().to_dict(),
        documents=len(d),document_statuses=d.status.value_counts().to_dict() if len(d) else {},
        factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_returns_computed=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['inventory','crosswalk','authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--include-shsz',action='store_true')
    a=p.parse_args();run(a.inventory,a.crosswalk,a.authorization,a.output,a.include_shsz)
