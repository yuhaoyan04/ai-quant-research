"""Rebuild native X and calendar-wide paired Y from one audited, pre-2025 release."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.clean_inputs import rank_native_features,label_positions,paired_open_close_labels
from index_build.sources import digest
from index_build.training_clock import verified_price_history
from index_paths import INDEX,ENHANCEMENT


SOURCE=INDEX.parent/'A-Share/data/processed/a_share_audited_research_v60'
SPEC=ENHANCEMENT/'config/data-integrity-20261208.json'
CALENDAR=ENHANCEMENT/'data/inception/20261125/calendar.csv'
NOTICES=INDEX.parent/'A-Share/data/a_share_full/delisting_notices_research_v2/listing_notices.csv'


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def checked_release(source=SOURCE):
    release=json.loads((source/'release.json').read_text())
    if (release['acceptance']['holdout_accessed'] or not release['acceptance']['research_dataset_passed']
            or release['acceptance']['unsupported_scaled_links']!=0):raise ValueError('Audited pre-2025 release required')
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest['holdout_accessed'] or manifest['end_date']>'2024-12-31':raise ValueError('Sealed outcomes forbidden')
    for name in ['history.parquet','manifest.json','factor_manifest.json']:
        if digest(source/name)!=release['files'][str((source/name).relative_to(INDEX.parent/'A-Share'))]:
            raise ValueError(f'Changed audited source {name}')
    return release


def daily_features(year,source=SOURCE,release=None,columns=None):
    release=release or json.loads((source/'release.json').read_text())
    path=source/f'daily/year={year}/data.parquet'
    if not 2010<=year<=2024:raise ValueError('Development years only')
    if digest(path)!=release['files'][str(path.relative_to(INDEX.parent/'A-Share'))]:raise ValueError(f'Changed native factors {year}')
    frame=pd.read_parquet(path,columns=columns)
    for key in ['trade_date','available_date']:
        if key in frame:frame[key]=frame[key].astype(str)
    if not frame.trade_date.between(f'{year}-01-01',f'{year}-12-31').all():raise ValueError('Partition date mismatch')
    if frame.duplicated(['trade_date','security_id']).any():raise ValueError('Duplicate canonical security/date')
    return frame


def build(output):
    if output.exists():raise ValueError('Use a new immutable data directory')
    cfg=json.loads(SPEC.read_text());release=checked_release();output.mkdir(parents=True)
    write(output/'protocol.json',dict(**cfg,implementation_sha256=digest(Path(__file__)),
        clean_inputs_sha256=digest(Path(__import__('index_build.clean_inputs',fromlist=['x']).__file__)),
        source_release_sha256=digest(SOURCE/'release.json'),spec_sha256=digest(SPEC)))
    calendar=pd.Index(pd.read_csv(CALENDAR,dtype=str).trade_date)
    calendar=calendar[(calendar>='2010-01-01')&(calendar<cfg['development_end_exclusive'])]
    pd.DataFrame({'trade_date':calendar}).to_csv(output/'price_calendar.csv',index=False)
    filters=[('canonical_security_day','=',True),('trade_date','<',datetime(2025,1,1))]
    events=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','trade_date','qfq_status'],
                           filters=[*filters,('qfq_status','=','unconfirmed_action_break'),('trade_date','>=',datetime(2010,1,1))])
    events.trade_date=events.trade_date.astype(str);events.to_csv(output/'price_link_events.csv',index=False)
    observed=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','trade_date'],
                             filters=[*filters,('observed_trade','=',True)])
    first=observed.groupby('security_id').trade_date.min();del observed
    notices=pd.read_csv(NOTICES,dtype=str)
    notices=notices.loc[notices.published_on.lt('2025-01-01')]
    columns=['security_id','instrument_id','trade_date','available_date','canonical_security_day',
             'exchange','observed_trade','is_st','trade_status',*cfg['features']]
    audits=[];imputations=[];clocks=[];cross_year=[];missing_reasons=[]
    for year in cfg['feature_years']:
        f=daily_features(year,release=release,columns=columns);source_rows=len(f)
        age=(pd.to_datetime(f.available_date)-pd.to_datetime(f.security_id.map(first))).dt.days
        base=(f.canonical_security_day&f.exchange.isin(['sh','sz'])&f.observed_trade
              &f.trade_status.eq(1)&f.is_st.eq(0)&age.ge(30)&f.available_date.lt('2025-01-01'))
        restricted=np.zeros(len(f),dtype=bool)
        for n in notices.itertuples(index=False):
            restricted |= ((f.instrument_id.eq(n.security_id)|f.security_id.eq(n.security_id))
                           &f.available_date.gt(n.published_on)).to_numpy()
        eligible=base&~restricted
        f=f.loc[eligible].copy();before_quality=len(f)
        clean=verified_price_history(f.security_id,f.trade_date,events,calendar,252)
        f=f.loc[clean].copy()
        if not f.available_date.gt(f.trade_date).all():raise ValueError('Feature availability clock is invalid')
        transformed,audit=rank_native_features(f,cfg['features']);imputations.append(audit)
        f[cfg['features']]=transformed.astype(np.float32)
        # Include the following year's first sessions, while never crossing the reserved boundary.
        first_day=f'{year}-01-01';last_day=min(f'{year+1}-01-20','2025-01-01')
        window=calendar[(calendar>=first_day)&(calendar<last_day)]
        raw=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','trade_date','qfq_return_1d','qfq_status',
            'trade_status','observed_trade','open','pre_close'],filters=[*filters,
                ('trade_date','>=',datetime.fromisoformat(first_day)),('trade_date','<',datetime.fromisoformat(last_day))])
        raw.trade_date=raw.trade_date.astype(str)
        wide={c:raw.pivot(index='trade_date',columns='security_id',values=c).reindex(window)
              for c in ['qfq_return_1d','qfq_status','trade_status','observed_trade','open','pre_close']}
        stopped=wide['qfq_status'].eq('no_trade')&wide['trade_status'].eq(0)
        valid=(wide['qfq_status'].eq('linked')&np.isfinite(wide['qfq_return_1d']))|stopped
        arrays=[(1+wide['qfq_return_1d']).where(~stopped,1.).to_numpy(),
                (wide['open']/wide['pre_close']).to_numpy(),valid.to_numpy(),wide['observed_trade'].eq(True).to_numpy()]
        open_label=np.full(arrays[0].shape,np.nan);close_label=open_label.copy()
        starts,ends,known,complete=label_positions(window,window)
        for i in np.flatnonzero(complete):
            op,cl=paired_open_close_labels(*[v[starts[i]:ends[i]+1] for v in arrays])
            open_label[i],close_label[i]=op,cl
        row=window.get_indexer(f.trade_date);col=wide['open'].columns.get_indexer(f.security_id)
        if min(row.min(),col.min())<0:raise ValueError('Feature keys absent from native prices')
        f['label']=open_label[row,col];f['close_label']=close_label[row,col]
        for name,positions in [('entry_date',starts),('label_end',ends),('label_known_date',known)]:
            f[name]=np.where(complete[row],window.to_numpy()[np.minimum(positions[row],len(window)-1)],'')
        f['rank_label']=f.groupby('trade_date').label.rank(pct=True)
        f['rank_label']=2*(f.rank_label-f.groupby('trade_date').rank_label.transform('mean'))
        f['rank_close_label']=f.groupby('trade_date').close_label.rank(pct=True)
        f['rank_close_label']=2*(f.rank_close_label-f.groupby('trade_date').rank_close_label.transform('mean'))
        f=f.drop(columns=['canonical_security_day','exchange','observed_trade','is_st','trade_status'])
        f.to_parquet(output/f'{year}.parquet',index=False)
        if f.label_known_date.gt('2024-12-31').any():raise ValueError('Label maturity crosses the sealed boundary')
        late=f.loc[f.trade_date.str.startswith(str(year))&f.label_end.str.startswith(str(year+1))&f.label.notna()]
        cross_year.append(dict(year=year,restored_cross_year_open_labels=len(late),
                              cross_year_feature_dates=int(late.trade_date.nunique())))
        mature=f.loc[f.label.notna()]
        clocks.append(dict(year=year,first=mature.trade_date.min(),last=mature.trade_date.max(),
            last_label_known=mature.label_known_date.max(),all_ordered=bool((mature.trade_date.lt(mature.entry_date)
                &mature.entry_date.lt(mature.label_end)&mature.label_end.lt(mature.label_known_date)).all())))
        missing_reasons.append(dict(year=year,insufficient_calendar=int((~complete[row]).sum()),
            incomplete_price_horizon=int((complete[row]&f.label.isna().to_numpy()).sum())))
        audits.append(dict(year=year,source_rows=source_rows,eligible_before_price_quality=before_quality,
            price_window_excluded=before_quality-len(f),feature_rows=len(f),securities=int(f.security_id.nunique()),
            finite_open_labels=int(f.label.notna().sum()),finite_close_labels=int(f.close_label.notna().sum()),
            rank_before_label_filter=True,feature_values_source='native_v60'))
        print(f'Native {year}: {len(f):,} feature rows, {f.label.notna().sum():,} open labels, {len(late):,} cross-year labels',flush=True)
    for name,records in [('label_audit.csv',audits),('clock_audit.csv',clocks),('cross_year_audit.csv',cross_year),
                         ('missing_label_reasons.csv',missing_reasons)]:pd.DataFrame(records).to_csv(output/name,index=False)
    pd.concat(imputations,ignore_index=True).to_csv(output/'imputation_audit.csv',index=False)
    write(output/'manifest.json',dict(scope='native_v60_development_features_and_paired_labels',
        feature_value_source='native_v60',features=cfg['features'],holdout_accessed=False,
        first_feature_year=2017,last_feature_year=2024,source_release_sha256=digest(SOURCE/'release.json'),
        raw_source_manifest_sha256=digest(SOURCE/'manifest.json'),listing_notices_sha256=digest(NOTICES),
        formal_trading_admission=False,files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output)
