"""Bounded independent raw BSE quotes for schema ambiguity and internal gaps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import WORKSPACE
from collect_full_history_evidence import capture,write,SOURCE


def collect(audit,output):
    if output.exists():raise ValueError('Use a new immutable source directory')
    output.mkdir(parents=True);(output/'raw').mkdir()
    unknown=pd.read_csv(SOURCE/'action_audit.csv');unknown=unknown.loc[unknown.action_evidence.eq('unconfirmed_break')&unknown.instrument_id.str.startswith('bj.')]
    ranges={code:(f.trade_date.min(),f.trade_date.max()) for code,f in unknown.groupby('instrument_id')}
    cal=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet')
    days=pd.Index(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    for row in pd.read_csv(audit/'internal_session_gaps.csv').itertuples(index=False):
        start=days[int(row.prior_session)];end=row.trade_date
        old=ranges.get(row.instrument_id,(start,end));ranges[row.instrument_id]=(min(start,old[0]),max(end,old[1]))
    def one(item):
        code,(start,end)=item
        if not '2006-01-01'<=start<=end<'2025-01-01':raise ValueError('Reserved dates forbidden')
        params=dict(secid='0.'+code[3:],klt=101,fqt=0,beg=start.replace('-',''),end=end.replace('-',''),lmt=10000,
                    fields1='f1,f2,f3,f4,f5,f6',fields2='f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61')
        try:
            obj,meta=capture(output/'raw'/f'{code}.json','https://push2his.eastmoney.com/api/qt/stock/kline/get',params)
            data=obj.get('data') or {}
            if obj.get('rc')!=0 or data.get('code')!=code[3:]:raise ValueError('Wrong code or missing data')
            f=pd.DataFrame([x.split(',') for x in data.get('klines',[])],columns=[
                'trade_date','open','close','high','low','lots','amount','amplitude','pct_chg','change','turnover'])
            if f.empty or not f.trade_date.between(start,end).all() or f.trade_date.duplicated().any():raise ValueError('Empty, duplicate or out-of-bound quotes')
            for col in f.columns[1:]:f[col]=pd.to_numeric(f[col],errors='coerce')
            f['pre_close']=f.close-f.change;f['volume']=100*f.lots
            f['reference_consistent']=f.pre_close.gt(0)&np.isfinite(f.pct_chg)&((100*(f.close/f.pre_close-1)-f.pct_chg).abs()<=.05)
            f['instrument_id']=code;f['source_sha256']=meta['sha256']
            return f,dict(instrument_id=code,status='ok',rows=len(f))
        except Exception as exc:return pd.DataFrame(),dict(instrument_id=code,status='failed',error=type(exc).__name__+': '+str(exc)[:200])
    frames=[];receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(f,receipt) in enumerate(pool.map(one,sorted(ranges.items()))):
            receipts.append(receipt)
            if not f.empty:frames.append(f)
            if i%20==0:print('Independent historical reference',i+1,'/',len(ranges),flush=True)
    pd.DataFrame(receipts).to_csv(output/'receipts.csv',index=False)
    if frames:pd.concat(frames,ignore_index=True).to_parquet(output/'quotes.parquet',index=False)
    write(output/'manifest.json',dict(scope='bounded_independent_reference_crosschecks',holdout_accessed=False,
        planned=len(ranges),completed=sum(r['status']=='ok' for r in receipts),new_models=0,new_backtests=0,
        implementation_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    if not frames:raise ValueError('No independent quote source succeeded; keep all gaps unresolved')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();collect(a.audit,a.output)
