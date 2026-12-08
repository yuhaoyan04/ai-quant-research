"""Request short bounded historical windows so server row caps cannot hide anchors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from collect_full_history_evidence import capture,write
from index_build.sources import digest


def run(audit,anomalies,output):
    if output.exists():raise ValueError('Use a new immutable quote capture directory')
    output.mkdir(parents=True);(output/'quotes').mkdir()
    f=pd.read_csv(audit/'unresolved_reference_rows.csv');a=pd.read_parquet(anomalies)
    keys=set(zip(f.instrument_id,f.trade_date))|set(zip(f.instrument_id,f.previous_date))
    keys|=set((r.security_id,str(r.trade_date.date())) for r in a.itertuples(index=False))
    if any(day>='2025-01-01' for _,day in keys):raise ValueError('Reserved quotes forbidden')
    def one(key):
        code,day=key;start=str((pd.Timestamp(day)-pd.Timedelta(days=8)).date())
        params=dict(code='cn_'+code[3:],start=start.replace('-',''),end=day.replace('-',''),stat=1,order='D',period='d',rt='json')
        try:
            obj,info=capture(output/'quotes'/f'{code}_{day}.json','https://q.stock.sohu.com/hisHq',params)
            rows=obj[0].get('hq',[]) if isinstance(obj,list) and len(obj)==1 and obj[0].get('status')==0 else []
            if not rows:raise ValueError('No quote response')
            if not all(start<=r[0]<=day for r in rows):raise ValueError('Out of bounds historical quote')
            return dict(instrument_id=code,trade_date=day,status='CAPTURED',target_present=any(r[0]==day for r in rows),rows=len(rows),sha256=info['sha256'])
        except Exception as e:return dict(instrument_id=code,trade_date=day,status='FAILED',error=str(e)[:160])
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(one,sorted(keys))):
            receipts.append(r)
            if i%75==0:print('Short-window quote anchors',i+1,'/',len(keys),flush=True)
    pd.DataFrame(receipts).to_csv(output/'receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='pre2025_quotes_only_no_strategy',planned=len(keys),
        source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0,
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','anomalies','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.anomalies,a.output)
