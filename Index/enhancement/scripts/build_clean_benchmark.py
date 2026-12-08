"""Rebuild pre-2025 reference baskets using native prices and the verified event roster."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.csi1000_history import schedule,required_prices,capital_values,replay
from index_build.sources import digest
from index_build.weekly_enhancement import rebalance_dates
from index_paths import ENHANCEMENT,REPLICATION
from build_clean_features import SOURCE,CALENDAR,checked_release,write
from check_historical_inputs import TICKER_CHANGES
import replicate_index_nav as accounting


LEGACY=ENHANCEMENT/'data/csi1000-retrospective-v1'
ARCHIVE=ENHANCEMENT/'data/inception/20261125'
CAPITAL=REPLICATION/'data/benchmark_v1'


def build(output):
    if output.exists():raise ValueError('Use a new immutable benchmark directory')
    checked_release();output.mkdir(parents=True)
    parent=json.loads((LEGACY/'summary.json').read_text())
    path=LEGACY/'event_targets.parquet'
    if digest(path)!=parent['outputs_sha256']['event_targets.parquet']:raise ValueError('Verified event metadata changed')
    roster=pd.read_parquet(path,columns=['effective_date','reference_date','source','variant','instrument_id'],
        filters=[('effective_date','<','2025-01-01'),('effective_date','>=','2020-01-01'),('variant','=','corrected_official_events')])
    reviews={d:pd.Index(f.instrument_id) for d,f in roster.loc[roster.source.eq('regular_review')].groupby('effective_date')}
    if len(reviews)!=10 or any(len(v)!=1000 for v in reviews.values()):raise ValueError('Incomplete official review roster')
    weights=pd.read_parquet(ARCHIVE/'complete_weight_snapshots.parquet',filters=[('index_code','=','000852'),
        ('weight_as_of','>=','2019-12-31'),('weight_as_of','<','2025-01-01')])
    checks=weights.groupby('weight_as_of').agg(rows=('instrument_id','size'),total=('normalized_benchmark_weight','sum'))
    if not checks.rows.eq(1000).all() or not np.allclose(checks.total,1,atol=1e-10):raise ValueError('Invalid archived close weights')
    sessions=pd.Index(pd.read_csv(CALENDAR,dtype=str).trade_date)
    dates=sessions[(sessions>='2019-12-31')&(sessions<'2025-01-01')]
    temporary=pd.read_csv(CAPITAL/'csi1000_temporary_events.csv',dtype={'index_code':str,'notice_id':str})
    temporary=temporary.loc[temporary.effective_date.between(dates[0],dates[-1])]
    updates=schedule(dates.tolist(),weights,reviews,temporary)
    requests=required_prices(dates,{'native_v60':updates})
    requests['quote_instrument_id']=requests.instrument_id
    for old,new,effective,_ in TICKER_CHANGES:
        use=requests.instrument_id.eq(old)&requests.trade_date.ge(effective)
        requests.loc[use,'quote_instrument_id']=new
    raw=pd.read_parquet(SOURCE/'history.parquet',columns=['instrument_id','security_id','trade_date','close','pre_close',
        'observed_trade','qfq_return_1d','qfq_status','trade_status'],filters=[('canonical_security_day','=',True),
        ('trade_date','>=',datetime(2019,1,1)),('trade_date','<',datetime(2025,1,1))])
    raw.trade_date=raw.trade_date.astype(str)
    raw=raw.sort_values(['security_id','trade_date'])
    raw['close']=raw.close.where(raw.observed_trade&raw.close.gt(0)).groupby(raw.security_id).ffill()
    raw['price_audit_status']=np.where(raw.qfq_status.eq('linked'),'verified_proportional_price',
        np.where(raw.qfq_status.eq('no_trade')&raw.trade_status.eq(0),'reported_no_trade','unverified'))
    raw['early_crosschecked_return']=np.nan
    panel=requests.merge(raw.rename(columns={'instrument_id':'quote_instrument_id'}),
                         on=['trade_date','quote_instrument_id'],how='left',validate='many_to_one')
    bad=~panel.price_audit_status.isin(['verified_proportional_price','reported_no_trade'])
    if bad.any():
        panel.loc[bad,['trade_date','instrument_id','qfq_status']].drop_duplicates().to_csv(output/'unverified_requests.csv',index=False)
        raise ValueError(f'{bad.sum()} required index prices remain unverified; do not seal')
    windows={(anchor,day):f.set_index('instrument_id',verify_integrity=True)[accounting.RETURN_COLUMNS]
             for (anchor,day),f in panel.groupby(['weight_as_of','trade_date'],sort=False)}
    capital,capital_source=capital_values(CAPITAL,SOURCE,updates);actions=accounting.capital_events(CAPITAL)
    capture=rebalance_dates(sessions,'2020-01-02','2024-12-31')|set(reviews)|set(temporary.effective_date)
    books=[]
    def observe(day,book,phase):
        if day in capture and phase=='reference_close':
            books.append(book.rename('benchmark_weight').rename_axis('instrument_id').reset_index().assign(
                trade_date=day,weight_phase=phase,source_status='reconstructed',publication_before_execution_verified=False))
    daily,targets=replay('native_v60',dates.tolist(),updates,windows,actions,capital,temporary,accounting,book_observer=observe)
    daily.to_csv(output/'daily.csv',index=False)
    pd.concat(books,ignore_index=True).to_parquet(output/'weekly_benchmark.parquet',index=False)
    targets.to_parquet(output/'event_targets.parquet',index=False)
    old=pd.read_parquet(LEGACY/'weekly_benchmark.parquet').set_index(['trade_date','instrument_id']).benchmark_weight
    current=pd.concat(books).set_index(['trade_date','instrument_id']).benchmark_weight
    if not old.index.sort_values().equals(current.index.sort_values()):raise ValueError('Reference constituent/date clock changed')
    difference=(current-old).abs().groupby('trade_date').agg(maximum_name_difference='max',total_absolute_difference='sum').reset_index()
    difference.to_csv(output/'legacy_weight_difference.csv',index=False)
    write(output/'manifest.json',dict(scope='native_v60_reconstructed_reference_baskets',holdout_accessed=False,
        source_release_sha256=digest(SOURCE/'release.json'),raw_source_manifest_sha256=digest(SOURCE/'manifest.json'),
        strategy_outcomes_read=False,reference_reconstruction_only=True,required_price_rows=len(panel),
        unverified_required_prices=0,official_reviews=len(reviews),temporary_events=len(temporary),
        first_close=dates[0],last_close=dates[-1],weekly_target_dates=len(books),formal_trading_admission=False,
        capital_source=capital_source,inputs_sha256={str(p):digest(p) for p in [path,ARCHIVE/'complete_weight_snapshots.parquet',
            CAPITAL/'csi1000_temporary_events.csv',CAPITAL/'gbbq.zip',Path(__file__),Path(accounting.__file__)]},
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print(f'Native reference: {len(daily)-1} returns, {len(books)} target dates; no unverified required marks',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output)
