"""Materialize isolated market/status fixes without reading factors or labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from index_build.sources import digest
from index_paths import WORKSPACE
from audit_reserved_market_quality import read_quality_columns
from audit_full_history import validate_files
from collect_full_history_evidence import write


def run(authorization,status,halts,shsz,output):
    if output.exists():raise ValueError('Use a fresh isolated market candidate')
    permission=json.loads(authorization.read_text())
    if permission['scope']!='isolated_data_quality_only' or permission['strategy_test_state']!='SEALED':raise ValueError('Missing isolated quality authorization')
    for p in [status,halts,shsz]:validate_files(p)
    if json.loads((halts/'summary.json').read_text())['remaining_missing_sessions']!=0:raise ValueError('Unproved missing calendar sessions')
    output.mkdir(parents=True)
    status_rows=pd.read_parquet(status/'bse_status_reconstruction.parquet');halt_rows=pd.read_csv(halts/'verified_halt_days.csv');halt_rows.trade_date=pd.to_datetime(halt_rows.trade_date)
    events=pd.read_csv(status/'effective_status_events.csv');other=pd.read_csv(shsz/'parsed_events.csv')
    events=pd.concat([events,other],ignore_index=True);events=events.loc[events.notice_date.le(events.effective_date)&events.effective_date.ge('2025-01-01')]
    events=events.sort_values(['effective_date','notice_date','article_code'])
    links=pd.read_csv(WORKSPACE/'Index/replication/config/security_code_links.csv')
    cal=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open']);days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    records=[]
    for year in [2025,2026]:
        raw=WORKSPACE/f'A-Share/data/a_share_full/daily/year={year}/data.parquet';f=read_quality_columns(raw)
        original_cols=f.columns.tolist();f.trade_date=pd.to_datetime(f.trade_date,format='mixed')
        if 'available_date' in f:f['available_date']=pd.to_datetime(f.available_date,format='mixed')
        f['reported_security_id']=f.security_id;f['reported_is_st']=f.is_st;f['source_original_row']=True
        f['status_provenance']='source_reported';f['listing_state']='LISTED'
        legal=pd.Series(True,index=f.index)
        for l in links.itertuples(index=False):
            f.loc[f.instrument_id.isin([l.prior_instrument_id,l.new_instrument_id]),'security_id']=l.prior_instrument_id
            legal&=~((f.instrument_id.eq(l.new_instrument_id)&f.trade_date.lt(l.effective_date))|(f.instrument_id.eq(l.prior_instrument_id)&f.trade_date.ge(l.effective_date)))
        rejected=f.loc[~legal].copy();rejected['identity_disposition']='obsolete_code_source_failure_row_archived'
        if len(rejected):
            if not rejected.quality_status.eq('fail').all() or not rejected.trade_status.eq(0).all():raise ValueError('Cannot exclude a potentially traded identity row')
        rejected.to_parquet(output/f'provider_obsolete_identity_rows_{year}.parquet',index=False);f=f.loc[legal].copy()
        f['observed_trade']=f.trade_status.eq(1)&f.volume.gt(0)&f.amount.gt(0)
        year_halts=halt_rows.loc[halt_rows.trade_date.dt.year.eq(year)].copy();added=[]
        for r in year_halts.itertuples(index=False):
            pos=days.get_indexer([r.trade_date])[0]
            if pos<0 or pos+1>=len(days):raise ValueError('No next-calendar metadata for halt row')
            added.append(dict(security_id=r.security_id,instrument_id=r.instrument_id,trade_date=r.trade_date,available_date=days[pos+1],
                is_st=np.nan,reported_is_st=np.nan,reported_security_id=None,trade_status=0,observed_trade=False,source_original_row=False,
                listing_state='LISTED',status_provenance='issuer_proved_calendar_only_halt',quality_status='calendar_only_issuer_proved_halt',
                quality_flags='not_tradable|no_observed_quote',halt_evidence_id=r.evidence_id))
        if added:f=pd.concat([f,pd.DataFrame(added)],ignore_index=True)
        bse=f.instrument_id.str.startswith('bj.');f.loc[bse,'is_st']=0;f.loc[bse,'status_provenance']='retrospective_issuer_notice_timeline'
        for (code,day),g in events.groupby(['instrument_id','effective_date'],sort=True):
            latest=g.notice_date.max();g=g.loc[g.notice_date.eq(latest)];states=set(g.is_st.astype(int));listing=set(g.listing_state.dropna())
            if len(states)!=1 or len(listing)>1:raise ValueError('Conflicting effective state must be adjudicated before materializing')
            mask=f.instrument_id.eq(code)&f.trade_date.ge(pd.Timestamp(day))
            if code.startswith('bj.'):f.loc[mask,'is_st']=next(iter(states))
            if listing:f.loc[mask,'listing_state']=next(iter(listing))
        if f.is_st.isna().any():raise ValueError('Remaining missing status')
        # Independently compiled keyed reconstruction must agree on every original BSE row.
        original_bse=f.loc[f.source_original_row&f.instrument_id.str.startswith('bj.'),['security_id','trade_date','is_st']].merge(status_rows[['security_id','trade_date','is_st']],on=['security_id','trade_date'],suffixes=('','_proof'),validate='one_to_one')
        if not original_bse.is_st.eq(original_bse.is_st_proof).all():raise ValueError('BSE state ledger and candidate differ')
        calendar=f.loc[~f.source_original_row]
        quote_fields=['open','high','low','close','pre_close','pct_chg','volume','amount']
        if not calendar[quote_fields].isna().all().all() or calendar.observed_trade.any():raise ValueError('Calendar row contains invented quotes')
        if f.duplicated(['security_id','trade_date']).any():raise ValueError('Canonical identity collision')
        path=output/f'year={year}/data.parquet';path.parent.mkdir();f.sort_values(['trade_date','security_id']).to_parquet(path,index=False)
        records.append(dict(year=year,rows=len(f),original_source_rows=len(f.loc[f.source_original_row]),
            obsolete_identity_rows_archived=len(rejected),calendar_only_halt_rows=len(calendar),missing_st=0,
            reconstructed_bse_status_rows=int(bse.sum()),original_selected_columns=original_cols,
            original_source_sha256=digest(raw),candidate_sha256=digest(path)))
        print('Isolated market candidate',year,'rows',len(f),'proved halt rows',len(calendar),'missing ST',0,flush=True)
    write(output/'manifest.json',dict(scope='isolated_reserved_market_quality_candidate',years=records,
        authorization_sha256=digest(authorization),source_manifests={str(p):digest(p/'manifest.json') for p in [status,halts,shsz]},
        source_code_sha256=digest(Path(__file__)),factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,
        strategy_outcomes_evaluated=0,strategy_test_state='SEALED',candidate_promoted=False,
        market_data_complete_history_sealed=False,physical_entitlements_certified=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['authorization','status','halts','shsz','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.authorization,a.status,a.halts,a.shsz,a.output)
