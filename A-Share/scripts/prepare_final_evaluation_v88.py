"""Causal continuation of the sealed 279-factor recipe; no Y enters X."""
import json,multiprocessing,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.factor_formula_audit import reconstruct
from quant_research.rich_factor_library import calculate as rich
from quant_research.feature_expansion import calculate_segment,cross_section
from quant_research.factor_extensions_v82 import calculate as additions
from quant_research.close1d_preprocessing import screen_signal_rows,impute_screened_day
from quant_research.listing_status import read_listing_notices,restrictions_at
from quant_research.holdout_authorization import evaluation_scope
from quant_research.execution_timeline import scheduled_returns
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'
OLD=ROOT/'data/processed/a_share_final_holdout_v66'
P=ROOT/'data/processed/a_share_research_v81'
CONFIG=ROOT/'config/final_evaluation_v88.yaml'
G=None


def chunk(job):
    number,indices=job;dest=B/f'factor_chunks/{number:04d}.parquet';receipt=dest.with_suffix('.json')
    if receipt.exists():
        r=json.loads(receipt.read_text());require(sha256(dest)==r['sha256'] and r['source_sha256']==sha256(__file__),'Changed factor chunk');return r
    parts=[];checks=0
    with np.errstate(all='ignore'),warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for j in indices:
            for _,s in G[j].groupby('qfq_segment_start_session',sort=False):
                s=s.reset_index(drop=True);r,a=rich(s),additions(s)
                if j==indices[0] and len(s)>=500 and s.trade_date.max()>=pd.Timestamp('2025-01-01'):
                    end=int(np.searchsorted(s.trade_date.to_numpy(),np.datetime64('2025-01-01')))
                    if end>0:
                        for fn,actual in [(rich,r),(additions,a)]:
                            np.testing.assert_allclose(fn(s.iloc[:end]).to_numpy(),actual.iloc[:end].to_numpy(),rtol=2e-5,atol=2e-7,equal_nan=True);checks+=1
                out=pd.concat([s[['security_id','trade_date']],calculate_segment(s),r,a],axis=1)
                keep=out.trade_date.ge('2025-01-01');parts.append(out.loc[keep])
    f=pd.concat(parts,ignore_index=True);dest.parent.mkdir(parents=True,exist_ok=True);f.attrs={};f.to_parquet(dest,index=False)
    record=dict(path=str(dest.relative_to(B)),rows=len(f),sha256=sha256(dest),source_sha256=sha256(__file__),prefix_checks=checks)
    save(receipt,record);return record


def main():
    global G
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25');pa.set_cpu_count(4)
    manifest=json.loads((OLD/'daily_final/manifest.json').read_text());old_release=OLD/'delivery_release.json'
    old_files=json.loads(old_release.read_text())['files']
    paths=[P/'history.parquet',OLD/'daily_final/history.parquet',OLD/'final_evaluation/inputs/keys.parquet',
        OLD/'final_evaluation/market.parquet',OLD/'windows/raw_windows.parquet',ROOT/'data/a_share_full/benchmark_indices.parquet',
        ROOT/'data/processed/a_share_benchmark_repair_v80/benchmark_indices.parquet',ROOT/'data/a_share_full/calendar.parquet',
        ROOT/'config/final_factor_columns_v82.yaml',OLD/'sources/notices/listing_notices.csv']
    files={str(p.relative_to(ROOT)):sha256(p) for p in paths}
    require(files[str((OLD/'daily_final/history.parquet').relative_to(ROOT))]==manifest['files']['history.parquet'],'Unpinned reserved source')
    for p in paths[1:5]:
        name=str(p.relative_to(ROOT));require(name in old_files and files[name]==old_files[name],'Reserved source differs from its sealed original')
    parent=json.loads((ROOT/'data/processed/a_share_research_v87/delivery_release.json').read_text())['files']
    require(files[str((P/'history.parquet').relative_to(ROOT))]==parent[str((P/'history.parquet').relative_to(ROOT))],'Research prefix changed')
    impl=[Path(__file__),ROOT/'src/quant_research/rich_factor_library.py',ROOT/'src/quant_research/feature_expansion.py',
        ROOT/'src/quant_research/factor_extensions_v82.py',ROOT/'src/quant_research/factor_formula_audit.py']
    freeze_plan(B/'preparation_plan.json',dict(source_sha256=sha256(__file__),files=files,implementation={str(p.relative_to(ROOT)):sha256(p) for p in impl},
        protocol_sha256=sha256(CONFIG),old_data_release_sha256=sha256(old_release),uses_labels_for_X=False,holdout_accessed=True))
    prefix=pd.read_parquet(P/'history.parquet');tail=pd.read_parquet(OLD/'daily_final/history.parquet',filters=[('trade_date','>=',pd.Timestamp('2025-01-01'))])
    h=pd.concat([prefix,tail],ignore_index=True).sort_values(['security_id','session_id']).reset_index(drop=True)
    require(not h.duplicated(['security_id','trade_date']).any(),'Ambiguous historical key')
    active=h.loc[h.observed_trade].copy();positions=np.flatnonzero(h.observed_trade);active=active.reset_index(drop=True)
    prior=active.groupby('security_id',sort=False).close.shift();linked=active.qfq_status.eq('linked').to_numpy()
    step=np.where(linked,active.pre_close/prior,1.);starts=np.maximum.accumulate(np.where(~linked,np.arange(len(active)),0))
    logs=pd.Series(-np.log(step)).groupby(starts,sort=False).cumsum().to_numpy()
    historical=active.trade_date.lt('2025-01-01').to_numpy()
    np.testing.assert_allclose(logs[historical],active.qfq_log_scale.to_numpy()[historical],atol=1e-8,rtol=1e-10)
    ratios=active.pre_close/prior
    declared=active.qfq_history_multiplier
    suffix=~historical
    nonidentity=suffix&linked&ratios.sub(1).abs().gt(1e-10).to_numpy()
    # An altered prefix may not silently turn an ordinary opening gap into an action.
    require(np.allclose(ratios[nonidentity],declared[nonidentity],atol=1e-8,rtol=1e-8),'New boundary ratio lacks the original action proof')
    active['qfq_log_scale']=logs;active['qfq_segment_start_session']=active.session_id.to_numpy()[starts]
    active['qfq_history_multiplier']=np.where(linked,ratios,np.nan)
    for col in ['qfq_log_scale','qfq_segment_start_session','qfq_history_multiplier']:h.loc[positions,col]=active[col].to_numpy()
    h.to_parquet(B/'history.parquet',index=False)
    cal=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    original=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',filters=[('instrument_id','=','sh.000300')])
    repaired=pd.read_parquet(ROOT/'data/processed/a_share_benchmark_repair_v80/benchmark_indices.parquet',filters=[('instrument_id','=','sh.000300')])
    bm=pd.concat([original.loc[original.trade_date.lt('2010-01-01')|original.trade_date.ge('2025-01-01')],repaired],ignore_index=True).sort_values('trade_date')
    bm['trade_date']=pd.to_datetime(bm.trade_date).astype('datetime64[ns]')
    require(bm.trade_date.is_unique,'Benchmark overlap');bm['market_return']=bm.close/bm.pre_close-1;bm['market_log_index']=np.log(bm.close)
    returns=pd.Series(bm.market_return.to_numpy(),index=pd.to_datetime(bm.trade_date)).reindex(days).to_numpy()
    print('Reconstructing canonical61 and boundary history',len(active),flush=True)
    values=reconstruct(active,returns);base=json.loads((P/'inputs/manifest.json').read_text())['factor_columns']
    tail=h.loc[h.trade_date.ge('2025-01-01')].copy();raw61=pd.DataFrame({n:values[n][suffix] for n in base})
    raw61[['security_id','trade_date']]=active.loc[suffix,['security_id','trade_date']].reset_index(drop=True)
    tail=tail.merge(raw61,on=['security_id','trade_date'],how='left',validate='one_to_one')
    prefix_check=active.trade_date.dt.year.eq(2024)
    reference=pd.read_parquet(P/'daily/year=2024/data.parquet',columns=['security_id','trade_date',*base]).set_index(['security_id','trade_date'])
    idx=pd.MultiIndex.from_frame(active.loc[prefix_check,['security_id','trade_date']]);target=reference.reindex(idx)
    for n in base:np.testing.assert_allclose(values[n][prefix_check],target[n],atol=1e-7,rtol=2e-5,equal_nan=True)
    print('Canonical61 research boundary reproduced',int(prefix_check.sum()),flush=True)
    checkpoint=pd.DataFrame({n:values[n][active.trade_date.ge('2024-01-01')] for n in base})
    checkpoint[['security_id','trade_date']]=active.loc[active.trade_date.ge('2024-01-01'),['security_id','trade_date']].reset_index(drop=True)
    checkpoint.to_parquet(B/'canonical61_checkpoint.parquet',index=False);np.save(B/'canonical_vol_checkpoint.npy',values['volatility_60d'])
    observed=active.loc[active.canonical_security_day & active.qfq_segment_start_session.notna()].merge(bm[['trade_date','market_return','market_log_index']],on='trade_date',validate='many_to_one').sort_values(['security_id','trade_date'])
    G=[s.reset_index(drop=True) for _,s in observed.groupby('security_id',sort=False)]
    jobs=[(i,list(range(j,min(j+32,len(G))))) for i,j in enumerate(range(0,len(G),32))];receipts=[]
    with ProcessPoolExecutor(max_workers=16,mp_context=multiprocessing.get_context('fork')) as pool:
        for future in as_completed([pool.submit(chunk,j) for j in jobs]):
            receipts.append(future.result());save(B/'factor_progress.json',dict(completed=len(receipts),planned=len(jobs)))
    added=pd.concat([pd.read_parquet(B/r['path']) for r in receipts],ignore_index=True)
    raw=tail.merge(added,on=['security_id','trade_date'],how='left',validate='one_to_one')
    for y in [2025,2026]:
        d=B/f'daily/year={y}';d.mkdir(parents=True,exist_ok=True);raw.loc[raw.trade_date.dt.year.eq(y)].to_parquet(d/'data.parquet',index=False)
    names=json.loads((ROOT/'data/processed/a_share_research_v82/inputs/manifest.json').read_text())['factor_columns']
    oldkeys=pd.read_parquet(OLD/'final_evaluation/inputs/keys.parquet',columns=['security_id','instrument_id','trade_date','available_date'])
    notices=read_listing_notices(OLD/'sources/notices/listing_notices.csv',pd.Timestamp('2026-11-25').date())
    first=pd.read_parquet(ROOT/'data/a_share_full/instrument_coverage.parquet',columns=['instrument_id','first_trade_date']).set_index('instrument_id').first_trade_date
    blocked={d:restrictions_at(notices,d).no_buy for d in pd.to_datetime(raw.available_date).dt.date.unique()}
    keep,audit=screen_signal_rows(pa.Table.from_pandas(raw),blocked,pd.Timestamp('2026-11-26').date(),require_signal_trade=True,
        first_trade_dates=pd.to_datetime(first),minimum_listing_age_days=30)
    chosen=raw.loc[keep].sort_values(['trade_date','security_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(chosen[oldkeys.columns].reset_index(drop=True),oldkeys.reset_index(drop=True),check_dtype=False)
    dest=B/'inputs';dest.mkdir(exist_ok=True);n=len(chosen)
    rank=np.lib.format.open_memmap(dest/'rank.npy',mode='w+',dtype='float32',shape=(n,279))
    rawrisk=np.lib.format.open_memmap(dest/'raw61.npy',mode='w+',dtype='float32',shape=(n,61))
    dates=chosen.trade_date.to_numpy();cuts=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1,n];stats=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        x=chosen.loc[a:b-1,names].to_numpy(float);rank[a:b]=cross_section(x,'rankx');rr=x[:,:61].copy();impute_screened_day(rr)
        require(np.isfinite(rr).all(),'Raw risk encoding contains infinity');rawrisk[a:b]=rr
        stats.append(dict(trade_date=str(dates[a])[:10],rows=b-a,missing=int(np.isnan(x).sum())))
    rank.flush();rawrisk.flush();oldkeys.to_parquet(dest/'keys.parquet',index=False);pd.DataFrame(stats).to_csv(dest/'preparation.csv',index=False)
    market=pd.read_parquet(OLD/'final_evaluation/market.parquet')
    vol=pd.Series(np.nan,index=h.index);vol.loc[positions]=values['volatility_60d']
    h['sigma']=vol.groupby(h.security_id,sort=False).transform(lambda x:x.ffill().shift()).fillna(.02)
    h['adv']=h.groupby('security_id',sort=False).amount.transform(lambda x:x.fillna(0).rolling(20,min_periods=1).mean().shift())
    patch=h.loc[h.trade_date.ge('2025-01-01'),['security_id','trade_date','sigma','adv','qfq_log_scale','qfq_status','qfq_history_multiplier']]
    market=market.drop(columns=[c for c in patch.columns[2:] if c in market]).merge(patch,on=['security_id','trade_date'],how='left',validate='many_to_one')
    market.to_parquet(B/'market.parquet',index=False)
    windows=pd.read_parquet(OLD/'windows/raw_windows.parquet');endpoints=tail[['security_id','trade_date','observed_trade','open','close','qfq_log_scale','qfq_segment_start_session']].merge(
        windows.loc[windows.clock.eq('close'),['security_id','trade_date','close','shares','amount','quote_valid','trades_valid']],on=['security_id','trade_date'],how='left',suffixes=('_official','_tail'),validate='one_to_one')
    scale=np.exp(endpoints.qfq_log_scale);ok=endpoints.quote_valid.fillna(False)&endpoints.trades_valid.fillna(False)&endpoints.shares.gt(0)&endpoints.amount.gt(0)
    endpoints['official_close']=endpoints.close_official*scale;endpoints['open']=endpoints.open*scale;endpoints['close']=(endpoints.close_tail*scale).where(ok)
    endpoints['vwap']=(endpoints.amount/endpoints.shares*scale).where(ok);endpoints['segment']=endpoints.qfq_segment_start_session
    labels=scheduled_returns(endpoints,days,end_exclusive='2026-11-26');labels.to_parquet(B/'labels.parquet',index=False)
    save(dest/'manifest.json',dict(rows=n,factor_columns=names,risk_columns=base,screening=audit,holdout_accessed=True,source_sha256=sha256(__file__),
        files={p.name:sha256(p) for p in dest.iterdir() if p.is_file()},prefix61_cells_checked=int(prefix_check.sum()*61),prefix_checks=sum(r['prefix_checks'] for r in receipts)))
    save(B/'preparation_acceptance.json',dict(status='PASS',source_sha256=sha256(__file__),inputs_sha256=sha256(dest/'manifest.json'),
        history_sha256=sha256(B/'history.parquet'),market_sha256=sha256(B/'market.parquet'),labels_sha256=sha256(B/'labels.parquet'),
        holdout_accessed=True,holdout_labels_used_for_X=False,rows=n))
    print('Prepared authorized279-factor evaluation',n,flush=True)


if __name__=='__main__':main()
