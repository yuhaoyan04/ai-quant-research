"""Reconstruct missing BSE flags from a complete, dated issuer-notice census.

The result is retrospective source reconstruction, not proof of an original
point-in-time vendor receipt. Raw is_st nulls are preserved in a keyed ledger.
"""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from index_build.history_risk_status import risk_status_events,latest_contemporaneous_states
from index_build.sources import digest
from collect_full_history_evidence import write,decode_json
from audit_full_history import validate_files

PARSER_SHA=digest(Path(__import__('index_build.history_risk_status',fromlist=['x']).__file__))


def run(source,quality,baseline,output):
    if output.exists():raise ValueError('Use a fresh BSE status audit')
    for p in [source,quality,baseline]:validate_files(p)
    output.mkdir(parents=True)
    scope=json.loads((baseline/'normal_status_scope.json').read_text())
    if scope['first_warning_effective']!='2025-05-06' or scope['original_point_in_time_receipt_proved']:raise ValueError('Initial normal-state evidence changed')
    receipts=pd.read_csv(source/'query_receipts.csv');notices=pd.read_csv(source/'notices.csv');docs=pd.read_csv(source/'document_receipts.csv').set_index('article_code')
    census=[]
    for r in receipts.itertuples(index=False):
        if r.status!='CAPTURED':raise ValueError('Incomplete BSE notice census')
        paths=sorted((source/'queries').glob(f'{r.instrument_id[3:]}_{r.trade_date}_*.json'))
        ids=set();totals=set()
        for path in paths:
            if path.name.endswith('.receipt.json'):continue
            data=decode_json(path.read_bytes())['data'];totals.add(data['total_hits']);page=[x['art_code'] for x in data['list']]
            if len(set(page))!=len(page) or ids.intersection(page):raise ValueError('Duplicate BSE announcement page')
            ids.update(page)
        if len(totals)!=1 or len(ids)!=next(iter(totals)):raise ValueError('Incomplete or changing BSE announcement totals')
        census.append(dict(instrument_id=r.instrument_id,end=r.trade_date,announcement_count=len(ids),all_pages_verified=True))
    events=[];rejected=[]
    # The only old-code risk-warning transitions have independently proved
    # historical code links in the two first-market-warning issuer originals.
    aliases={'920305':'835305','920680':'839680'}
    for n in notices.drop_duplicates(['instrument_id','article_code']).itertuples(index=False):
        if n.article_code not in docs.index or docs.loc[n.article_code,'status']!='CAPTURED':raise ValueError('BSE selected original document missing')
        meta=docs.loc[n.article_code];text=(source/'text'/f'{n.article_code}.txt').read_text()
        if digest(source/'pdf'/f'{n.article_code}.pdf')!=meta.pdf_sha256 or digest(source/'text'/f'{n.article_code}.txt')!=meta.text_sha256:raise ValueError('BSE original changed')
        parsed=risk_status_events(text,n.notice_date)
        for e in parsed:
            if not e['controlling_for_document_day']:continue
            if not n.notice_date<=e['effective_date']<'2027-01-01':
                rejected.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,effective_date=e['effective_date'],reason='not_contemporaneous_or_outside_authorized_dates'));continue
            identity=re.search(r'(?<!\d)(?:'+n.instrument_id[3:]+'|'+aliases.get(n.instrument_id[3:],n.instrument_id[3:])+r')(?!\d)',text.split('\f',1)[0])
            if not identity:raise ValueError('Unproved issuer code on an effective risk event')
            events.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,notice_date=n.notice_date,
                pdf_url=meta.pdf_url,pdf_sha256=meta.pdf_sha256,text_sha256=meta.text_sha256,**e))
    e=pd.DataFrame(events).drop_duplicates(['instrument_id','effective_date','is_st','article_code'])
    e.to_csv(output/'effective_status_events.csv',index=False);pd.DataFrame(rejected).to_csv(output/'rejected_event_candidates.csv',index=False)
    p=pd.concat([pd.read_parquet(quality/f'raw-{y}-missing_st.parquet',columns=['security_id','instrument_id','trade_date','is_st']) for y in [2025,2026]],ignore_index=True)
    if not p.is_st.isna().all() or not p.instrument_id.str.startswith('bj.').all():raise ValueError('BSE missing-status scope changed')
    p['reported_is_st']=p.is_st;p['is_st']=0;p['listing_state']='LISTED';p['status_evidence_id']='initial_normal_and_complete_notice_census'
    p['status_provenance']='retrospective_issuer_notice_timeline';p['status_pit_receipt_proved']=False
    for (code,day),group in e.groupby(['instrument_id','effective_date'],sort=True):
        values,latest=latest_contemporaneous_states(group.to_dict('records'),day)
        if len(values)!=1:raise ValueError('Conflicting BSE effective states')
        controls=group.loc[group.notice_date.eq(latest)];state=next(iter(values))
        mask=p.instrument_id.eq(code)&p.trade_date.ge(pd.Timestamp(day))
        p.loc[mask,'is_st']=state;p.loc[mask,'status_evidence_id']=','.join(sorted(set(controls.article_code)))
        listing=set(controls.listing_state.dropna())
        if len(listing)>1:raise ValueError('Conflicting BSE listing states')
        if listing:p.loc[mask,'listing_state']=next(iter(listing))
    if p.duplicated(['security_id','trade_date']).any() or p.is_st.isna().any():raise ValueError('Incomplete BSE status reconstruction')
    p.to_parquet(output/'bse_status_reconstruction.parquet',index=False)
    p.groupby(['instrument_id','is_st','listing_state']).size().rename('rows').reset_index().to_csv(output/'status_counts.csv',index=False)
    pd.DataFrame(census).to_csv(output/'verified_notice_census.csv',index=False)
    write(output/'summary.json',dict(scope='isolated_reserved_bse_status_reconstruction',input_null_rows=len(p),remaining_null_rows=0,
        risk_warning_rows=int(p.is_st.eq(1).sum()),delisting_period_rows=int(p.listing_state.eq('DELISTING_PERIOD').sum()),
        delisted_rows=int(p.listing_state.eq('DELISTED').sum()),notice_census_securities=len(census),effective_events=len(e),
        original_is_st_nulls_preserved=True,status_pit_receipt_proved=False,formal_trading_admission=False,
        source_manifests={str(v):digest(v/'manifest.json') for v in [source,quality,baseline]},
        parser_sha256=PARSER_SHA,source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('BSE missing statuses reconstructed',len(p),'remaining nulls',0,'effective events',len(e),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','quality','baseline','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.source,a.quality,a.baseline,a.output)
