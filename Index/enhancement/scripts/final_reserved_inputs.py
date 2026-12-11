"""Immutable inputs, starting capital, and dated market data for the final evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_supervised_quote_study import ANALYSIS,DATA,read_json,put
from audit_weekly_subsets_independent import digest
from study_adjusted_weekly import daily_market

FIRST,LAST,DEV_END='2025-01-02','2026-11-25','2024-12-31'
NAME='csi1000-final-reserved-20261211-v1'
OUT,PRIVATE=ANALYSIS/NAME,DATA/NAME
PANEL='csi1000-final-quote-inputs-20261211-v1'
BASE='csi1000-final-baseline-inputs-20261211-v1'
MODEL='csi1000-final-model-inputs-20261211-v1'
RISK='csi1000-final-risk-inputs-20261211-v2'
FAST='csi1000-fast-shape-risk-scales-20261211-v1'
SLOW='csi1000-shape-risk-scales-20261211-v1'
MEAN,PASSIVE='hgb_mean_fast20','passive_weekly'
SOURCES=('hgb_cardinal','hgb_blend_cubic')
AUX={s+'_unscaled':s for s in SOURCES}
ARMS=(MEAN,PASSIVE,*AUX)
CARRY={MEAN:('csi1000-consensus-portfolios-20261211-v1',MEAN),
       PASSIVE:('csi1000-consensus-portfolios-20261211-v1',PASSIVE),
       **{s+'_unscaled':('csi1000-alpha-shape-portfolios-20261211-v1',s) for s in SOURCES}}
PLAN=ANALYSIS/'csi1000-final-freeze-20261211-v1/protocol.json'
PLAN_PIN='a7f3dcec4849a8726a3d332f1e900437687cfa8655722a330205926af27871ed'
MARKET_COLUMNS=['trade_date','security_id','instrument_id','available_date','adjustment_segment',
                'reference_proxy_return','amount','execution_eligible','open','close','pre_close','is_st','modeled_volume_capacity']


def original_state():
    if digest(PLAN)!=PLAN_PIN:raise ValueError('Final protocol changed')
    spec=read_json(PLAN);root=ANALYSIS.parent.parent
    for f,h in spec['source_bindings'].items():
        if digest(root/f)!=h:raise ValueError(f)
    old=DATA/'causal-adjusted-quotes-20261210-v1'
    path=old/'year=2024/data.parquet'
    binding=next(x for x in read_json(old/'manifest.json')['years'] if x['year']==2024)
    assert digest(path)==binding['sha256']
    q=pd.read_parquet(path,columns=MARKET_COLUMNS,filters=[('trade_date','>=',pd.Timestamp('2024-12-30'))])
    q.trade_date=q.trade_date.astype(str)
    states=[];report={}
    for arm,(name,oldarm) in CARRY.items():
        pub=ANALYSIS/name;mf=read_json(pub/'manifest.json')
        for f in ['daily.csv','summary.json']:assert digest(pub/f)==mf['files_sha256'][f]
        part=f'plans/{oldarm}/2024/data.parquet';p=DATA/name/part
        assert digest(p)==read_json(pub/'summary.json')['private_parts_sha256'][part]
        plan=pd.read_parquet(p,filters=[('trade_date','=','2024-12-30')]).set_index('security_id',verify_integrity=True)
        ledger=pd.read_csv(pub/'daily.csv',float_precision='round_trip').query('strategy==@oldarm').set_index('trade_date')
        ids=plan.index
        opening=plan.postfill_weight.to_numpy()*plan.postfill_nav_cny.iat[0]
        cash=plan.postfill_cash_cny.iat[0]
        errors=[]
        for day in ['2024-12-30',DEV_END]:
            over,intra,_,_,_,_=daily_market(q.loc[q.trade_date.eq(day)],ids)
            if day==DEV_END:opening=hold*over
            hold=opening*intra
            row=ledger.loc[day]
            errors.extend([abs(hold.sum()-row.close_stock_cny),abs(hold.sum()+cash-row.nav),abs(cash-row.post_trade_cash_cny)])
        assert max(errors)<1e-4 and np.all(np.isfinite(hold)) and np.min(hold)>=0
        states.append(pd.DataFrame({'strategy':arm,'security_id':ids,'stock_cny':hold,'cash_cny':cash}))
        report[arm]=dict(nav=float(hold.sum()+cash),cash_cny=float(cash),stock_cny=float(hold.sum()),
            max_original_ledger_error_cny=float(max(errors)),source_parts_sha256=digest(p),source_daily_sha256=digest(pub/'daily.csv'))
    return pd.concat(states,ignore_index=True),report


def prepare_state():
    states,report=original_state()
    OUT.mkdir(exist_ok=True);PRIVATE.mkdir(exist_ok=True)
    path=PRIVATE/'opening_state.parquet'
    if path.exists():
        pd.testing.assert_frame_equal(states,pd.read_parquet(path),check_exact=True)
        assert read_json(OUT/'opening_state.json')['by_account']==report
        return
    states.to_parquet(path,index=False,compression='zstd')
    put(OUT/'opening_state.json',dict(date=DEV_END,by_account=report,private_state_sha256=digest(path),
        reconstruction='Last archived full-support postfill holdings in CNY multiplied by remaining session marks, no rescaling.'))


class Market:
    def __init__(self,root,ids,years,keep_from=None):
        self.ids=pd.Index(sorted(ids))
        frames=[]
        for year in years:
            path=root/f'year={year}/data.parquet'
            cols=MARKET_COLUMNS
            if keep_from is not None and str(year)<keep_from[:4]:
                cols=['trade_date','security_id','available_date','adjustment_segment','reference_proxy_return','amount']
            q=pq.ParquetFile(path).read(columns=cols).to_pandas()
            q=q.loc[q.security_id.isin(self.ids)].copy()
            q.trade_date=q.trade_date.astype(str);q.available_date=q.available_date.astype(str)
            if not q.trade_date.str.startswith(str(year)).all():raise ValueError(path)
            frames.append(q)
        data=pd.concat(frames,ignore_index=True)
        self.calendar=pd.Index(sorted(data.trade_date.unique()))
        next_day=dict(zip(self.calendar[:-1],self.calendar[1:]))
        known=data.available_date.le(data.trade_date.map(next_day).fillna(''))
        def past(key):
            return data.assign(value=data[key].where(known)).pivot(index='trade_date',columns='security_id',values='value').reindex(columns=self.ids)
        self.adv=past('amount').rolling(20,min_periods=20).mean().fillna(0)
        segment=past('adjustment_segment')
        self.vol=past('reference_proxy_return').rolling(60,min_periods=60).std().where(segment.eq(segment.shift(60)))
        if keep_from is not None:
            data=data.loc[data.trade_date.ge(keep_from)]
            self.adv=self.adv.loc[keep_from:];self.vol=self.vol.loc[keep_from:]
        self.days={day:frame.set_index('security_id',verify_integrity=True) for day,frame in data.groupby('trade_date')}

    def opening(self,day):
        quote=self.days[day]
        over,intra,buy,sell,cap,missing=daily_market(quote.reset_index(),self.ids)
        return over,intra,buy,sell,cap,missing

    def execution(self,stamp,cap):
        adv=self.adv.loc[stamp].to_numpy(float);vol=self.vol.loc[stamp].to_numpy(float)
        previous=self.days[stamp].reindex(self.ids)
        locked=~(previous.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&previous.is_st.notna().to_numpy())
        return adv,vol,np.minimum(.05*adv,cap),locked|~np.isfinite(vol)|~np.isfinite(adv)|(adv<=0)


def build_lock():
    import inspection_final_reserved as ins
    return ins.collect()
