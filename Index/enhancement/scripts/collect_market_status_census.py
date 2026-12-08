"""Census historical warning notices independently of native ST transition flags.

This metadata-only pass detects potential entire episodes absent from the native
flags; agreement at native change dates alone is not a completeness certificate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import pandas as pd
from collect_cninfo_history_proofs import post,API
from collect_full_history_evidence import write
from index_build.sources import digest


def run(output):
    if output.exists():raise ValueError('Use a fresh independent status census')
    output.mkdir(parents=True);(output/'queries').mkdir()
    jobs=[(year,market,term) for year in range(2006,2025) for market in ['sse','szse'] for term in ['风险警示','特别处理']]
    def one(job):
        year,market,term=job;seen=set();rows=[];total=None
        params=dict(pageNum=1,pageSize=30,column=market,tabName='fulltext',plate='sh' if market=='sse' else 'sz',stock='',searchkey=term,secid='',category='',trade='',seDate=f'{year}-01-01~{year}-12-31',sortName='time',sortType='desc',isHLtitle='true')
        try:
            for page in range(1,301):
                params['pageNum']=page;file=output/'queries'/f'{year}_{market}_{term}_{page}.json';o=post(file,API,params)
                items=o.get('announcements') or [];ids=[str(r['announcementId']) for r in items]
                count=int(o.get('totalAnnouncement',len(items)))
                if total is None:total=count
                if count!=total or len(items)>30 or len(ids)!=len(set(ids)) or seen.intersection(ids):raise ValueError('Invalid or unstable census page')
                seen.update(ids)
                for item in items:
                    day=str(pd.Timestamp(item['announcementTime'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date())
                    if not f'{year}-01-01'<=day<=f'{year}-12-31':raise ValueError('Out-of-bound notice date')
                    title=re.sub(r'<[^>]+>','',item['announcementTitle'])
                    rows.append(dict(stock_code=item['secCode'],article_code='CNI'+str(item['announcementId']),notice_date=day,title=title,document_url='https://static.cninfo.com.cn/'+item['adjunctUrl'].lstrip('/'),query_market=market,query_term=term,query_sha256=digest(file)))
                if not o.get('hasMore'):break
            else:raise ValueError('Incomplete census pagination')
            if len(seen)!=total:raise ValueError('Census count mismatch')
            return rows,dict(year=year,market=market,term=term,status='CAPTURED',reported_total=total,unique_announcements=len(seen))
        except Exception as e:return rows,dict(year=year,market=market,term=term,status='FAILED',error=type(e).__name__+': '+str(e)[:180])
    rows=[];receipts=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,(r,q) in enumerate(pool.map(one,jobs)):
            rows.extend(r);receipts.append(q)
            pd.DataFrame(receipts).to_csv(output/'query_receipts.partial.csv',index=False)
            if n%4==0:print('Independent ST census',n+1,'/',len(jobs),q,flush=True)
    f=pd.DataFrame(rows);f.to_csv(output/'all_query_notices.csv',index=False)
    f.drop_duplicates(['stock_code','article_code']).to_csv(output/'unique_notices.csv',index=False)
    pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_exchange_wide_risk_notice_metadata_census',query_jobs=len(jobs),failed_queries=sum(r['status']=='FAILED' for r in receipts),unique_notices=len(f.drop_duplicates(['stock_code','article_code'])),primary_documents_not_yet_parsed=True,native_flags_not_used_to_select_queries=True,new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Market-wide historical status census complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.output)
