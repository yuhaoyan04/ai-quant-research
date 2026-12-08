"""Isolated, explicitly authorized market-data QA; no labels or strategy results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from collect_full_history_evidence import write
from index_build.sources import digest
from index_paths import WORKSPACE


ALLOWED={'security_id','instrument_id','trade_date','available_date','open','high','low','close','pre_close',
    'pct_chg','volume','amount','trade_status','is_st','quality_status','quality_flags'}


def read_quality_columns(path):
    names=pq.ParquetFile(path).schema_arrow.names
    selected=[n for n in names if n in ALLOWED]
    required={'instrument_id','trade_date','open','high','low','close','pre_close','pct_chg','volume','amount','trade_status','is_st'}
    if not required.issubset(selected):raise ValueError('Missing raw market QA columns')
    return pd.read_parquet(path,columns=selected)


def run(authorization,output):
    if output.exists():raise ValueError('Use a fresh isolated quality audit directory')
    a=json.loads(authorization.read_text())
    if a['scope']!='isolated_data_quality_only' or a['user_authorization']!='允许隔离数据质检，保持策略测试封存':raise ValueError('Missing explicit isolated QA authorization')
    if any(a[k] for k in ['model_fitting_enabled','model_selection_enabled','strategy_returns_enabled','training_labels_enabled']):raise ValueError('Outcome access must remain disabled')
    output.mkdir(parents=True);summaries=[]
    paths=[WORKSPACE/'A-Share/data/a_share_full/daily',WORKSPACE/'A-Share/data/processed/a_share_research_20060104_20261125_v1/daily_panel/daily']
    links=pd.read_csv(WORKSPACE/'Index/replication/config/security_code_links.csv');c=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open']);days=pd.Index(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    for root in paths:
        namespace='raw' if root==paths[0] else 'processed'
        for year in [2025,2026]:
            path=root/f'year={year}/data.parquet';f=read_quality_columns(path)
            f.trade_date=pd.to_datetime(f.trade_date,format='mixed');f=f.sort_values(['instrument_id','trade_date']).reset_index(drop=True)
            if not f.trade_date.ge(a['start_inclusive']).all() or not f.trade_date.lt(a['end_exclusive']).all():raise ValueError('Data-quality scope exceeded')
            f['canonical_security_id']=f.instrument_id
            legal=pd.Series(True,index=f.index)
            for link in links.itertuples(index=False):
                f.loc[f.instrument_id.isin([link.prior_instrument_id,link.new_instrument_id]),'canonical_security_id']=link.prior_instrument_id
                legal &= ~((f.instrument_id.eq(link.new_instrument_id)&f.trade_date.lt(link.effective_date))|(f.instrument_id.eq(link.prior_instrument_id)&f.trade_date.ge(link.effective_date)))
            prices=f[['open','high','low','close']];geometry=(np.isfinite(prices).all(axis=1)&prices.gt(0).all(axis=1)&f.high.ge(prices.max(axis=1))&f.low.le(prices.min(axis=1)))
            active=f.trade_status.eq(1)&f.volume.gt(0)&f.amount.gt(0)
            implied=100*(f.close/f.pre_close-1)
            consistent=np.isfinite(implied)&f.pre_close.gt(0)&implied.sub(f.pct_chg).abs().le(.05)
            checks=dict(active_invalid_ohlc=active&~geometry,active_invalid_reference=active&~consistent,
                invalid_negative_volume=f.volume.lt(0)|f.amount.lt(0),missing_st=f.is_st.isna(),
                invalid_st=f.is_st.notna()&~f.is_st.isin([0,1]),invalid_code_interval=~legal,
                duplicate_security_day=legal&f.duplicated(['canonical_security_id','trade_date'],keep=False),
                invalid_calendar=~f.trade_date.isin(days))
            counts={n:int(mask.sum()) for n,mask in checks.items()}
            for name,mask in checks.items():
                if mask.any():f.loc[mask,list(f.columns)].to_parquet(output/f'{namespace}-{year}-{name}.parquet',index=False)
            valid=f.loc[legal].sort_values(['canonical_security_id','trade_date']).copy();previous=valid.groupby('canonical_security_id').is_st.shift()
            transitions=valid.loc[previous.notna()&valid.is_st.ne(previous)&valid.is_st.notna(),['canonical_security_id','instrument_id','trade_date','is_st']].copy()
            transitions['previous_is_st']=previous.loc[transitions.index];transitions.to_csv(output/f'{namespace}-{year}-st-transitions.csv',index=False)
            sid=days.get_indexer(valid.trade_date);prior=pd.Series(sid,index=valid.index).groupby(valid.canonical_security_id).shift();missing=sid-prior-1
            gaps=valid.loc[missing.gt(0),['canonical_security_id','instrument_id','trade_date']].copy();gaps['missing_sessions']=missing.loc[gaps.index];gaps.to_csv(output/f'{namespace}-{year}-internal-gaps.csv',index=False)
            summaries.append(dict(namespace=namespace,year=year,rows=len(f),active_rows=int(active.sum()),
                first_date=str(f.trade_date.min().date()),last_date=str(f.trade_date.max().date()),
                anomalies=counts,internal_gap_intervals=len(gaps),missing_internal_sessions=int(gaps.missing_sessions.sum()),
                st_transitions=len(transitions),source_sha256=digest(path),decoded_columns=sorted(ALLOWED&set(f.columns))))
            print('Isolated market QA',namespace,year,'rows',len(f),'anomalies',counts,flush=True)
    write(output/'summary.json',dict(scope='explicitly_authorized_isolated_market_quality_only',panels=summaries,
        authorization_sha256=digest(authorization),source_code_sha256=digest(Path(__file__)),
        model_fits=0,model_selections=0,strategy_outcomes_evaluated=0,label_columns_decoded=0,
        test_strategy_state='SEALED',market_quality_certified=False))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['authorization','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.authorization,a.output)
