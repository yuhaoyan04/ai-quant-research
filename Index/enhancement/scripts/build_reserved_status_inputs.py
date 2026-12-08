"""Build risk-status transition keys across year boundaries, using metadata only."""
import argparse
from pathlib import Path
import pandas as pd
from collect_full_history_evidence import SOURCE,write
from index_paths import WORKSPACE
from index_build.sources import digest


def run(output):
    if output.exists():raise ValueError('Use fresh reserved status keys')
    output.mkdir(parents=True)
    columns=['security_id','instrument_id','trade_date','is_st']
    f=pd.read_parquet(SOURCE/'history.parquet',columns=columns)
    f=f.loc[~f.instrument_id.str.startswith('bj.')].sort_values(['security_id','trade_date']).groupby('security_id',sort=False).tail(1)
    frames=[f]
    links=pd.read_csv(WORKSPACE/'Index/replication/config/security_code_links.csv')
    sources=[]
    for year in [2025,2026]:
        path=WORKSPACE/f'A-Share/data/a_share_full/daily/year={year}/data.parquet';p=pd.read_parquet(path,columns=columns);p.trade_date=pd.to_datetime(p.trade_date,format='mixed');legal=pd.Series(True,index=p.index)
        for l in links.itertuples(index=False):
            p.loc[p.instrument_id.isin([l.prior_instrument_id,l.new_instrument_id]),'security_id']=l.prior_instrument_id
            legal&=~((p.instrument_id.eq(l.new_instrument_id)&p.trade_date.lt(l.effective_date))|(p.instrument_id.eq(l.prior_instrument_id)&p.trade_date.ge(l.effective_date)))
        frames.append(p.loc[legal&~p.instrument_id.str.startswith('bj.')]);sources.append(dict(year=year,sha256=digest(path)))
    f=pd.concat(frames,ignore_index=True).sort_values(['security_id','trade_date']);previous=f.groupby('security_id').is_st.shift()
    t=f.loc[f.trade_date.ge('2025-01-01')&previous.notna()&f.is_st.notna()&f.is_st.ne(previous)].copy();t['previous_is_st']=previous.loc[t.index];t.trade_date=t.trade_date.dt.strftime('%Y-%m-%d')
    t.to_csv(output/'native_transitions.csv',index=False)
    pd.DataFrame(columns=['instrument_id','trade_date','article_code','notice_date']).to_csv(output/'notices.csv',index=False)
    pd.DataFrame(columns=['article_code','status']).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='reserved_status_keys_only_with_cross_year_boundary',transitions=len(t),price_or_outcome_columns_decoded=0,source_panels=sources,new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Reserved cross-year ST transition keys',len(t),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
