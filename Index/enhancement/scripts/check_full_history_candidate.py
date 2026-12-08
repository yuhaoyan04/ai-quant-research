"""Independently verify all repaired history, 61 native factors and six bounded labels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import WORKSPACE
from build_clean_features import SOURCE,write

AS=WORKSPACE/'A-Share'
sys.path.insert(0,str(AS/'src'))
from quant_research.data_audit_v75 import compare,calendar_return


def check(root,output):
    if output.exists():raise ValueError('Use a fresh independent audit directory')
    output.mkdir(parents=True)
    raw_meta=json.loads((root/'raw_manifest.json').read_text())
    if digest(root/'history.parquet')!=raw_meta['history_sha256']:raise ValueError('Candidate history changed')
    manifest=json.loads((root/'manifest.json').read_text())
    c=pd.read_parquet(AS/'data/a_share_full/calendar.parquet')
    days=pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    days=days[days<pd.Timestamp('2025-01-01')];width=len(days)
    h=pd.read_parquet(root/'history.parquet').sort_values(['security_id','session_id']).reset_index(drop=True)
    if h.trade_date.max()>=pd.Timestamp('2025-01-01') or h.duplicated(['security_id','trade_date']).any():raise ValueError('Invalid dates or keys')
    a=h.loc[h.observed_trade].copy().reset_index(drop=True)
    cols=['security_id','trade_date','instrument_id','open','high','low','close','volume','amount','observed_trade','trade_status','is_st']
    canonical=bool(raw_meta.get('identity_proofs_manifest_sha256'))
    if canonical:
        from audit_canonical_history import run as audit_originals
        audit_originals(root,output/'canonical_originals')
        original=None
    else:original=pd.read_parquet(SOURCE/'history.parquet',columns=cols).sort_values(['security_id','trade_date']).reset_index(drop=True)
    status_meta=raw_meta.get('status_proofs_manifest_sha256')
    calendar_rows=0;reconstructed_status_rows=0
    if status_meta:
        from audit_full_history import validate_files
        proofs=root/'status_proofs';validate_files(proofs)
        if digest(proofs/'manifest.json')!=status_meta:raise ValueError('Status evidence changed')
        original_rows=h.loc[h.source_original_row,cols].copy().reset_index(drop=True)
        original_rows['is_st']=h.loc[h.source_original_row,'reported_is_st'].to_numpy()
        if not canonical:pd.testing.assert_frame_equal(original_rows,original,check_exact=True,check_dtype=False)
        added=h.loc[~h.source_original_row].copy()
        ledger=pd.read_csv(proofs/'verified_halt_days.csv');ledger['trade_date']=pd.to_datetime(ledger.trade_date)
        actual=pd.MultiIndex.from_frame(added[['security_id','trade_date']])
        expected=pd.MultiIndex.from_frame(ledger[['security_id','trade_date']])
        if len(actual)!=len(expected) or not actual.isin(expected).all():raise ValueError('Calendar rows differ from proved halt days')
        quote_cols=['open','high','low','close','pre_close','pct_chg','volume','amount','qfq_return_1d']
        if not added[quote_cols].isna().all().all() or added.observed_trade.any() or not added.trade_status.eq(0).all():
            raise ValueError('Synthetic quotes or executable halt rows')
        scope=json.loads((proofs/'normal_status_scope.json').read_text())
        if scope['classification']!='retrospectively_reconstructed_normal' or scope['original_point_in_time_receipt_proved']:
            raise ValueError('Retrospective status provenance changed')
        mask=h.exchange.eq('bj')&h.reported_is_st.isna()&h.trade_date.ge(pd.Timestamp('2021-11-15'))&h.trade_date.lt(pd.Timestamp('2025-01-01'))
        if not h.loc[mask,'is_st'].eq(0).all() or not h.loc[mask,'status_provenance'].eq(scope['classification']).all():
            raise ValueError('Invalid reconstructed BSE status')
        corrected=pd.Series(False,index=h.index)
        if raw_meta.get('status_transition_proofs_manifest_sha256'):
            status_changes=pd.read_csv(root/'applied_status_corrections.csv')
            keys=pd.MultiIndex.from_frame(h[['instrument_id','trade_date']])
            expected=pd.MultiIndex.from_arrays([status_changes.instrument_id,pd.to_datetime(status_changes.trade_date)])
            corrected.iloc[keys.get_indexer(expected)]=True
        pd.testing.assert_series_equal(h.loc[~mask&~corrected,'is_st'],h.loc[~mask&~corrected,'reported_is_st'],check_names=False)
        calendar_rows=len(added);reconstructed_status_rows=int(mask.sum())
        if calendar_rows!=raw_meta['calendar_only_rows'] or reconstructed_status_rows!=raw_meta['reconstructed_status_rows']:
            raise ValueError('Status reconstruction count changed')
    elif not canonical:pd.testing.assert_frame_equal(h[cols],original,check_exact=True)
    del original
    source_ids=pd.Index(h.security_id.unique());mapping={v:i for i,v in enumerate(source_ids)}
    hkeys=h.security_id.map(mapping).to_numpy(int)*width+h.session_id.to_numpy(int)
    if not (np.diff(hkeys)>0).all():raise ValueError('Ambiguous canonical history')
    same=h.security_id.eq(h.security_id.shift()).to_numpy();continuous=same&h.session_id.diff().eq(1).to_numpy()
    epoch=np.cumsum(~continuous|(~h.observed_trade&h.trade_status.ne(0)).to_numpy())
    previous=a.close.shift().to_numpy(float);reference=a.pre_close.to_numpy(float)
    r=a.close.to_numpy()/reference-1
    proved=a.action_evidence.isin(['ordinary','dividend_terms','primary_document','dated_quote_identity_reference',
                                  'dated_quote_and_action_terms','actual_rights_primary_document','source_schema_reference_correction',
                                  'independent_ordinary_reference']).to_numpy()
    valid=np.isfinite(r)&(reference>0)&(abs(100*r-a.pct_chg.to_numpy())<=.05)
    linked=(np.diff(epoch[h.observed_trade],prepend=-1)==0)&proved&valid
    if not np.array_equal(linked,a.qfq_status.eq('linked')):raise ValueError('Invalid accepted reference chain')
    step=np.where(linked,reference/previous,1.)
    compare(a.qfq_history_multiplier,np.where(linked,step,np.nan),'repaired action ratios',atol=1e-14,rtol=1e-12)
    compare(a.qfq_return_1d,np.where(linked,r,np.nan),'repaired reference returns',atol=1e-13)
    starts=np.maximum.accumulate(np.where(~linked,np.arange(len(a)),0))
    cumulative=np.cumsum(-np.log(step));origin=np.where(starts>0,cumulative[np.maximum(starts-1,0)],0.)
    logs=cumulative-origin;log_error=compare(a.qfq_log_scale,logs,'independent cumulative scale',atol=1e-9,rtol=1e-12)
    compare(a.qfq_segment_start_session,a.session_id.to_numpy()[starts],'independent segment IDs')
    compare(a.qfq_multiplier,np.exp(logs-pd.Series(logs).groupby(starts,sort=False).transform('last')),'display multipliers',atol=1e-9,rtol=1e-10)
    from quant_research.daily_factors import compute
    from quant_research.daily_factors_v2 import compute as extras
    market=pd.read_parquet(AS/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close','pre_close','pct_chg'],
        filters=[('instrument_id','=','sh.000300'),('trade_date','<','2025-01-01')]).sort_values('trade_date')
    mr=market.close/market.pre_close-1;usable=np.isfinite(mr)&market.pre_close.gt(0)&(abs(100*mr-market.pct_chg)<=.05)
    benchmark=pd.Series(mr.where(usable).to_numpy(),index=pd.to_datetime(market.trade_date)).reindex(days).to_numpy()
    print('Independently recalculating 61 factors for the repaired full history',flush=True)
    values=compute(a);values.update(extras(a,benchmark))
    contiguous=a.security_id.eq(a.security_id.shift())&a.session_id.diff().eq(1)&a.qfq_segment_start_session.eq(a.qfq_segment_start_session.shift())
    returns=pd.Series(r).where(contiguous);up=returns.gt(0).astype(float).where(returns.notna());flat=returns.eq(0).astype(float).where(returns.notna())
    values.update(up_day_ratio_60d=up.rolling(60).mean().to_numpy(),zero_return_share_20d=flat.rolling(20).mean().to_numpy(),
                  up_volume_share_20d=((a.volume*up).rolling(20).sum()/a.volume.rolling(20).sum()).to_numpy())
    names=manifest['factor_columns']
    if set(names)!=set(values) or len(names)!=61:raise ValueError('Incomplete independent factor coverage')
    active_keys=hkeys[h.observed_trade]
    e=pd.read_parquet(root/'adjusted_endpoints.parquet');ek=e.security_id.map(mapping).to_numpy(int)*width+days.get_indexer(e.trade_date)
    order=np.argsort(ek);e=e.iloc[order].reset_index(drop=True);ek=ek[order]
    windows=pd.read_parquet(SOURCE/'raw_windows.parquet');wk=windows.security_id.map(mapping).to_numpy(int)*width+days.get_indexer(windows.trade_date)
    order=np.argsort(wk);windows=windows.iloc[order].reset_index(drop=True);wk=wk[order]
    years=[]
    for year in range(2010,2025):
        path=root/f'daily/year={year}/data.parquet'
        if digest(path)!=manifest['partitions'][str(year)]['sha256']:raise ValueError('Changed annual partition')
        f=pd.read_parquet(path);sessions=days.get_indexer(f.trade_date);keys=f.security_id.map(mapping).to_numpy(int)*width+sessions
        ai=np.searchsorted(active_keys,keys);safe=np.minimum(ai,len(active_keys)-1);present=(ai<len(active_keys))&(active_keys[safe]==keys)
        errors={}
        for name in names:
            expected=np.full(len(f),np.nan);expected[present]=values[name][safe[present]]
            errors[name]=compare(f[name],expected,f'{year} {name}',atol=1e-8,rtol=1e-6)
        ei=np.searchsorted(ek,keys)
        if not np.array_equal(ek[ei],keys):raise ValueError('Endpoint/raw keys differ')
        scale=f.qfq_multiplier.to_numpy()
        compare(e.open.to_numpy()[ei],f.open.to_numpy()*scale,f'{year} open endpoint',atol=1e-10,rtol=1e-12)
        compare(e.official_close.to_numpy()[ei],f.close.to_numpy()*scale,f'{year} closing mark',atol=1e-10,rtol=1e-12)
        wi=np.searchsorted(wk,keys);ws=np.minimum(wi,len(wk)-1);found=(wi<len(wk))&(wk[ws]==keys)
        window=windows.iloc[ws];valid=found&window.quote_valid.to_numpy(bool)&window.trades_valid.to_numpy(bool)&window.shares.gt(0).to_numpy()&window.amount.gt(0).to_numpy()
        for name,raw in [('close',window.close.to_numpy()),('vwap',(window.amount/window.shares).to_numpy())]:
            compare(e[name].to_numpy()[ei],np.where(valid,raw*scale,np.nan),f'{year} {name} endpoint',atol=1e-10,rtol=1e-10)
        labels={}
        for horizon in [1,5]:
            for col,off in [('entry_date',1),(f'exit{horizon}d_date',horizon+1),(f'label{horizon}d_known_date',horizon+2)]:
                expected=np.full(len(f),np.datetime64('NaT','ns'));ok=sessions+off<width;expected[ok]=days.to_numpy()[sessions[ok]+off]
                if not np.array_equal(f[col].to_numpy(),expected,equal_nan=True):raise ValueError('Label maturity/calendar differs')
            for name in ['open','close','vwap']:
                expected=calendar_return(ek,keys,sessions,width,horizon,e[name].to_numpy(),e.segment.to_numpy(),e.observed_trade.to_numpy(bool),f.observed_trade.to_numpy(bool))
                col=f'{name}{horizon}d';compare(f[col],expected,f'{year} {col}',atol=1e-12,rtol=1e-12)
                labels[col]=int(np.isfinite(expected).sum())
        row=dict(year=year,rows=len(f),factor_max_errors=errors,finite_labels=labels,status='PASS')
        years.append(row);write(output/f'year-{year}.json',row);print('Repaired full-history independent audit',year,'PASS',flush=True)
    receipt=dict(scope='all_repaired_native_history_and_derived_partitions',arithmetic_passed=True,rows=len(h),
        daily_rows=sum(x['rows'] for x in years),years=15,all_factors_checked=61,all_labels_checked=6,
        action_repairs=raw_meta['repair_count'],remaining_unknown_connections=int(a.qfq_status.eq('unconfirmed_action_break').sum()),
        original_reported_ohlcv_status_unchanged=True,calendar_only_rows=calendar_rows,
        reconstructed_status_rows=reconstructed_status_rows,independent_scale_max_error=log_error,
        global_complete_history_sealed=False,holdout_rows_decoded=0,new_fits=0,new_backtests=0,
        candidate_manifest_sha256=digest(root/'manifest.json'),source_code_sha256=digest(Path(__file__)))
    write(output/'summary.json',receipt);write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();check(a.root,a.output)
