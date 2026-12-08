"""Fresh full-history, all-factor, six-label and matrix audit; no model fitting.

The factor builder used factor_formula_audit.reconstruct. This audit instead
uses the original daily_factors / daily_factors_v2 formulas, with the documented
three exact-zero indicator corrections. Labels use integer calendar joins.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,json,multiprocessing
from pathlib import Path
import numpy as np,pandas as pd
import pyarrow as pa
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.data_audit_v75 import compare,imputed_transforms,target_transforms,offset_lookup,calendar_return

BASE=ROOT/'data/processed/a_share_data_integrity_v75'
DATA=ROOT/'data/processed/a_share_audited_research_v60'
MATRIX=ROOT/'data/processed/a_share_end_to_end_v60/inputs'
C={}


def save(name,data):
    p=BASE/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def setup():
    c=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet')
    full=pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    require(not full.has_duplicates,'Duplicate exchange sessions')
    days=full[full<pd.Timestamp('2025-01-01')];width=len(days)
    h=pd.read_parquet(DATA/'history.parquet').sort_values(['security_id','session_id']).reset_index(drop=True)
    require(h.trade_date.max()<pd.Timestamp('2025-01-01'),'History crossed research boundary')
    require(not h.duplicated(['security_id','trade_date']).any(),'Duplicate history keys')
    session=h.session_id.to_numpy(int)
    require((session>=0).all() and (session<width).all(),'History session outside bounded calendar')
    require(np.array_equal(days.to_numpy()[session],h.trade_date.to_numpy()),'History date/calendar mismatch')
    next_day=full.to_numpy()[session+1]
    require(np.array_equal(next_day,h.available_date.to_numpy()),'History availability is not next session')
    obs=h.observed_trade.to_numpy(bool);p=h[['open','high','low','close']].to_numpy(float)
    geometry=np.isfinite(p).all(axis=1)&(p>0).all(axis=1)&(p[:,1]>=p.max(axis=1))&(p[:,2]<=p.min(axis=1))
    require((geometry|~obs).all(),'Observed daily OHLC geometry conflict')
    require(not (obs&(h.volume.lt(0)|h.amount.lt(0))).any(),'Observed negative daily quantity')
    a=h.loc[obs].copy().reset_index(drop=True)
    same=h.security_id.eq(h.security_id.shift()).to_numpy();continuous=same&(h.session_id.diff().to_numpy()==1)
    epoch=np.cumsum(~continuous|(~obs&h.trade_status.ne(0).to_numpy()))
    active_epoch=epoch[obs];previous=a.close.shift().to_numpy();reference=a.pre_close.to_numpy(float)
    ret=a.close.to_numpy()/reference-1
    consistent=np.isfinite(ret)&np.isfinite(reference)&(reference>0)&(abs(ret*100-a.pct_chg.to_numpy())<=.05)
    approved=a.action_evidence.isin(['ordinary','dividend_terms','primary_document']).to_numpy()
    linked=(np.diff(active_epoch,prepend=-1)==0)&consistent&approved
    require(np.array_equal(linked,a.qfq_status.eq('linked').to_numpy()),'Unexpected action/reference link')
    step=np.where(linked,reference/previous,1.)
    compare(a.qfq_history_multiplier,np.where(linked,step,np.nan),'daily action ratio',atol=1e-13,rtol=1e-12)
    start=np.maximum.accumulate(np.where(~linked,np.arange(len(a)),0))
    compare(a.qfq_segment_start_session,a.session_id.to_numpy()[start],'segment start')
    cumulative=np.cumsum(-np.log(step));origin=np.where(start>0,cumulative[np.maximum(start-1,0)],0.)
    logs=cumulative-origin
    log_error=compare(a.qfq_log_scale,logs,'cumulative adjusted scale',atol=1e-9,rtol=1e-12)
    compare(a.qfq_return_1d,np.where(linked,ret,np.nan),'reference adjusted return',atol=1e-12)
    anchor=pd.Series(logs).groupby(start,sort=False).transform('last').to_numpy()
    compare(a.qfq_multiplier,np.exp(logs-anchor),'terminal display scale',atol=1e-9,rtol=1e-10)
    require(not (linked&a.action_evidence.eq('unconfirmed_break').to_numpy()).any(),'Unproved action smoothed')
    ordinary=linked&a.action_evidence.eq('ordinary').to_numpy()
    compare(step[ordinary],np.ones(ordinary.sum()),'ordinary gaps must retain identity',atol=1e-10)
    proof=pd.read_parquet(DATA/'dated_action_proofs.parquet');proof.trade_date=pd.to_datetime(proof.trade_date)
    a['previous_close']=previous
    terms=a.loc[a.action_evidence.eq('dividend_terms'),['instrument_id','trade_date','pre_close','previous_close']].merge(proof,on=['instrument_id','trade_date'],validate='one_to_one',how='left')
    require(terms.expected_reference.notna().all(),'A dated action lacks its dated proof')
    policy=yaml.safe_load((ROOT/'config/data_repair_v60.yaml').read_text())
    tolerance=policy['reference_price_tolerance_cny']+policy['vendor_factor_relative_tolerance']*abs(terms.previous_close)
    require((abs(terms.pre_close-terms.expected_reference)<=tolerance).all(),'Dated terms conflict with reference price')
    source_codes=pd.Index(sorted(h.security_id.unique()));mapping={v:i for i,v in enumerate(source_codes)}
    ids=h.security_id.map(mapping).to_numpy(int);hkeys=ids*width+session
    require((np.diff(hkeys)>0).all(),'Ambiguous sorted history key')
    C.update(history=h,active=a,days=days,width=width,mapping=mapping,hkeys=hkeys,active_keys=hkeys[obs])
    save('history_acceptance.json',dict(status='PASS',rows=len(h),observed_rows=len(a),linked_rows=int(linked.sum()),
        dated_terms_checked=len(terms),ordinary_open_gaps_preserved=int((ordinary&(abs(a.open.to_numpy()/previous-1)>.05)).sum()),
        unproved_links=0,max_independent_log_error=log_error,holdout_rows_decoded=0,
        financial_pit='ASSUMPTION_not_independently_proved'))
    print('History and dated action chain verified:',len(h),flush=True)
    # Separate original formula implementations, not the builder's reconstruct.
    from quant_research.daily_factors import compute as base_factors
    from quant_research.daily_factors_v2 import compute as extra_factors
    market=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close','pre_close','pct_chg'],
        filters=[('instrument_id','=','sh.000300'),('trade_date','<','2025-01-01')]).sort_values('trade_date')
    mr=market.close/market.pre_close-1;valid=np.isfinite(mr)&market.pre_close.gt(0)&(abs(100*mr-market.pct_chg)<=.05)
    benchmark=pd.Series(mr.where(valid).to_numpy(),index=pd.to_datetime(market.trade_date)).reindex(days).to_numpy()
    print('Independently recomputing all61 factor formulas...',flush=True)
    factors=base_factors(a);factors.update(extra_factors(a,benchmark))
    same=a.security_id.eq(a.security_id.shift())&a.session_id.diff().eq(1)&a.qfq_segment_start_session.eq(a.qfq_segment_start_session.shift())
    returns=pd.Series(ret).where(same);up=returns.gt(0).astype(float).where(returns.notna())
    flat=returns.eq(0).astype(float).where(returns.notna())
    factors.update(up_day_ratio_60d=up.rolling(60).mean().to_numpy(),zero_return_share_20d=flat.rolling(20).mean().to_numpy(),
        up_volume_share_20d=((a.volume*up).rolling(20).sum()/a.volume.rolling(20).sum()).to_numpy())
    names=yaml.safe_load((ROOT/'config/final_factor_columns_v32.yaml').read_text())['factor_columns']
    require(set(factors)==set(names) and len(names)==61,'Independent factor coverage incomplete')
    C['factors']=factors;C['names']=names
    ep=pd.read_parquet(DATA/'adjusted_endpoints.parquet');epkeys=ep.security_id.map(mapping).to_numpy(int)*width+days.get_indexer(ep.trade_date)
    order=np.argsort(epkeys);ep=ep.iloc[order].reset_index(drop=True);epkeys=epkeys[order]
    require((np.diff(epkeys)>0).all(),'Duplicate adjusted endpoint keys')
    C.update(ep=ep,epkeys=epkeys)
    w=pd.read_parquet(DATA/'raw_windows.parquet');wkeys=w.security_id.map(mapping).to_numpy(int)*width+days.get_indexer(w.trade_date)
    order=np.argsort(wkeys);C.update(windows=w.iloc[order].reset_index(drop=True),wkeys=wkeys[order])
    keys=pd.read_parquet(MATRIX/'keys.parquet');require(not keys.duplicated(['security_id','trade_date']).any(),'Duplicate model keys')
    require(keys.trade_date.max()<pd.Timestamp('2025-01-01'),'Model signal crossed boundary')
    require(keys.available_date.max()<pd.Timestamp('2025-01-01'),'Model order availability crossed boundary')
    C['keys']=keys
    C['arrays']={name:np.load(MATRIX/(name+'.npy'),mmap_mode='r') for name in ['raw','rank','z','open5d','close5d']}
    for name,value in C['arrays'].items():require(value.shape==(len(keys),61 if name in ['raw','rank','z'] else 4),'Unexpected matrix shape: '+name)
    coverage=pd.read_parquet(ROOT/'data/a_share_full/instrument_coverage.parquet',columns=['instrument_id','first_trade_date'],filters=[('first_trade_date','<','2025-01-01')])
    C['first']=pd.to_datetime(coverage.set_index('instrument_id').first_trade_date)
    from quant_research.listing_status import read_listing_notices
    C['notices']=read_listing_notices(ROOT/'data/a_share_full/delisting_notices_research_v2/listing_notices.csv',pd.Timestamp('2024-12-31').date())
    earliest={}
    for notice in C['notices']:
        earliest[notice.security_id]=min(earliest.get(notice.security_id,notice.published_on),notice.published_on)
    C['earliest_notice']=earliest
    print('Independent factors complete; checking annual tables and model matrices',flush=True)


def year_audit(year):
    f=pd.read_parquet(DATA/f'daily/year={year}/data.parquet');days=C['days'];width=C['width'];names=C['names']
    require(f.trade_date.dt.year.eq(year).all() and not f.duplicated(['security_id','trade_date']).any(),'Invalid annual row keys')
    session=days.get_indexer(f.trade_date);require((session>=0).all(),'Annual date outside calendar')
    k=f.security_id.map(C['mapping']).to_numpy(int)*width+session
    hi=np.searchsorted(C['hkeys'],k);require((C['hkeys'][hi]==k).all(),'Annual/history mismatch')
    h=C['history'].iloc[hi]
    for name in h.columns:
        a,b=f[name].reset_index(drop=True),h[name].reset_index(drop=True)
        require(a.equals(b),'Annual raw field differs from history: '+name)
    ai=np.searchsorted(C['active_keys'],k);present=ai<len(C['active_keys']);safe=np.minimum(ai,len(C['active_keys'])-1)
    present &= C['active_keys'][safe]==k
    factors={}
    for name in names:
        expected=np.full(len(f),np.nan);expected[present]=C['factors'][name][safe[present]]
        error=compare(f[name],expected,f'{year} factor {name}',atol=1e-8,rtol=1e-6)
        factors[name]=dict(valid=int(np.isfinite(expected).sum()),missing=int(np.isnan(expected).sum()),infinite=int(np.isinf(expected).sum()),max_abs_error=error)
    ep=C['ep'];ek=C['epkeys'];ei=np.searchsorted(ek,k);require((ek[ei]==k).all(),'Annual/endpoint key mismatch')
    q=f.qfq_multiplier.to_numpy(float)
    for name,raw in [('open','open'),('official_close','close')]:compare(ep[name].to_numpy(float)[ei],f[raw].to_numpy(float)*q,f'{year} {name} endpoint',atol=1e-10,rtol=1e-12)
    wi=np.searchsorted(C['wkeys'],k);safe=np.minimum(wi,len(C['wkeys'])-1);has=(wi<len(C['wkeys']))&(C['wkeys'][safe]==k)
    window=C['windows'].iloc[safe]
    tradable=has&window.quote_valid.to_numpy(bool)&window.trades_valid.to_numpy(bool)&window.shares.gt(0).to_numpy()&window.amount.gt(0).to_numpy()
    for name,raw in [('close',window.close.to_numpy(float)),('vwap',(window.amount/window.shares).to_numpy(float))]:
        want=np.where(tradable,raw*q,np.nan)
        compare(ep[name].to_numpy(float)[ei],want,f'{year} minute {name} endpoint',atol=1e-10,rtol=1e-10)
    label_stats={}
    for horizon in (1,5):
        for field,off in [('entry_date',1),(f'exit{horizon}d_date',horizon+1),(f'label{horizon}d_known_date',horizon+2)]:
            want=np.full(len(f),np.datetime64('NaT','ns'));valid=session+off<width;want[valid]=days.to_numpy()[session[valid]+off]
            require(np.array_equal(f[field].to_numpy(),want,equal_nan=True),f'{year} label clock mismatch: {field}')
        for name in ['open','close','vwap']:
            expected=calendar_return(ek,k,session,width,horizon,ep[name].to_numpy(float),ep.segment.to_numpy(float),ep.observed_trade.to_numpy(bool),f.observed_trade.to_numpy(bool))
            column=f'{name}{horizon}d';compare(f[column],expected,f'{year} {column}',atol=1e-12,rtol=1e-12)
            label_stats[column]=dict(valid=int(np.isfinite(expected).sum()),missing=int(np.isnan(expected).sum()))
    # Reconstruct the signal pool from known ST/halt/IPO/announcement metadata.
    first=pd.to_datetime(f.instrument_id.map(C['first'])).to_numpy(dtype='datetime64[D]')
    available=f.available_date.to_numpy(dtype='datetime64[D]');signal=f.trade_date.to_numpy(dtype='datetime64[D]')
    keep=f.is_st.eq(0).to_numpy()&f.observed_trade.to_numpy(bool)&f.trade_status.ne(0).to_numpy()&(available<np.datetime64('2025-01-01'))
    keep &= ~np.isnat(first)&(first<=signal)&((available-first)>=np.timedelta64(30,'D'))
    notice_date=pd.to_datetime(f.security_id.map(C['earliest_notice'])).to_numpy(dtype='datetime64[D]')
    keep &= ~(available>notice_date)
    key_positions=np.flatnonzero(C['keys'].trade_date.dt.year.to_numpy()==year);key_rows=C['keys'].iloc[key_positions]
    expected_keys=f.loc[keep,['security_id','trade_date']].sort_values(['trade_date','security_id']).reset_index(drop=True)
    require(expected_keys.equals(key_rows[['security_id','trade_date']].reset_index(drop=True)),'Signal pool differs from known-only screen')
    lookup=pd.MultiIndex.from_frame(f[['security_id','trade_date']]);idx=lookup.get_indexer(pd.MultiIndex.from_frame(key_rows[['security_id','trade_date']]))
    require((idx>=0).all(),'Model row not in raw panel');selected=f.iloc[idx].reset_index(drop=True)
    require(np.array_equal(selected.label5d_known_date.to_numpy(),key_rows.known5.to_numpy(),equal_nan=True),'Model maturity drift')
    dates=selected.trade_date.to_numpy();bounds=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1,len(selected)]
    fill_stats=dict(missing=0,infinities=0,zero_fallback_cells=0);errors={n:0. for n in ['raw','rank','z','Y']}
    for left,right in zip(bounds[:-1],bounds[1:]):
        rows=key_positions[left:right];v=selected[names].iloc[left:right].to_numpy(float)
        raw,rank,z,stat=imputed_transforms(v)
        for n in fill_stats:fill_stats[n]+=stat[n]
        for n,want in [('raw',raw),('rank',rank),('z',z)]:
            errors[n]=max(errors[n],compare(C['arrays'][n][rows],want.astype('float32'),f'{year} matrix {n}',atol=1e-6 if n=='z' else 0,rtol=1e-6 if n=='z' else 0))
        for label in ['close5d','open5d']:
            y=selected[label].iloc[left:right].to_numpy(float)
            compare(key_rows[label].iloc[left:right],y,f'{year} model key label {label}',atol=0)
            errors['Y']=max(errors['Y'],compare(C['arrays'][label][rows],target_transforms(y),f'{year} targets {label}',atol=1e-12,rtol=1e-12))
    out=dict(year=year,status='PASS',rows=len(f),model_rows=len(selected),factors=factors,labels=label_stats,fill=fill_stats,matrix_max_errors=errors)
    save(f'years/{year}.json',out);return out


def main(workers):
    BASE.mkdir(parents=True,exist_ok=True);setup();results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for future in as_completed([pool.submit(year_audit,y) for y in range(2010,2025)]):
            row=future.result();results.append(row);print('Year passed',row['year'],row['rows'],row['model_rows'],flush=True)
    results.sort(key=lambda r:r['year'])
    require(sum(r['rows'] for r in results)==12448093,'Unexpected full daily row inventory')
    require(sum(r['model_rows'] for r in results)==11448840,'Unexpected full model row inventory')
    save('daily_matrix_acceptance.json',dict(status='PASS',years=15,daily_rows=sum(r['rows'] for r in results),model_rows=sum(r['model_rows'] for r in results),
        factors_independently_recalculated=61,labels_independently_recalculated=6,
        total_missing_X_filled=sum(r['fill']['missing'] for r in results),total_inf_X_preserved=sum(r['fill']['infinities'] for r in results),
        zero_fallback_cells=sum(r['fill']['zero_fallback_cells'] for r in results),holdout_rows_decoded=0,new_fits=0,new_backtests=0,
        source_sha256=sha256(__file__),helper_sha256=sha256(ROOT/'src/quant_research/data_audit_v75.py')))
    print('Full daily/factor/label/matrix acceptance complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);main(p.parse_args().workers)
