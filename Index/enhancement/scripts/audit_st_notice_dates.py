"""Verify original risk-warning dates without assigning status from current names."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd

from index_build.history_risk_status import risk_status_events,latest_contemporaneous_states
from index_build.sources import digest
from index_build.announcement_text import notice_lifecycle
from audit_full_history import validate_files
from index_paths import WORKSPACE
from collect_full_history_evidence import write

PARSER_SHA_AT_IMPORT=digest(Path(__import__('index_build.history_risk_status',fromlist=['x']).__file__))
SOURCE_SHA_AT_IMPORT=digest(Path(__file__))


def run(source,output,supplements=()):
    if output.exists():raise ValueError('Use a fresh ST audit directory')
    roots=[source,*supplements]
    for root in roots:validate_files(root)
    output.mkdir(parents=True)
    transitions=pd.read_csv(source/'native_transitions.csv');events=[];unread=[];superseded=[];all_notices=[];documents={}
    for root in roots:
        if (root/'notices.csv').exists():all_notices.append(pd.read_csv(root/'notices.csv'))
        docs=pd.read_csv(root/'document_receipts.csv')
        for meta in docs.loc[docs.status.eq('CAPTURED')].itertuples(index=False):documents[meta.article_code]=(root,meta)
    notices=pd.concat(all_notices,ignore_index=True).drop_duplicates(['instrument_id','article_code'])
    for notice in notices.itertuples(index=False):
        if notice_lifecycle(notice.title)=='CANCELLED':
            unread.append(dict(article_code=notice.article_code,reason='explicitly_cancelled_original_retained_not_admitted'));continue
        if (any(v in notice.title for v in ['债券','公司债']) and '股票' not in notice.title) or any(v in notice.title for v in ['评级','中诚信','联合信用']):
            unread.append(dict(article_code=notice.article_code,reason='bond_or_third_party_rating_notice_not_stock_status'));continue
        if notice.article_code not in documents:
            unread.append(dict(article_code=notice.article_code,reason='original_document_not_captured'));continue
        root,meta=documents[notice.article_code]
        fmt=getattr(meta,'document_format','PDF')
        original=root/getattr(meta,'document_path',f'pdf/{notice.article_code}.pdf')
        original_sha=getattr(meta,'document_sha256',meta.pdf_sha256)
        text=root/'text'/f'{notice.article_code}.txt'
        if digest(original)!=original_sha or digest(text)!=meta.text_sha256:raise ValueError('Risk-warning original source changed')
        content=text.read_text();first_page=content.split('\f',1)[0]
        if not re.search(r'(?<!\d)'+notice.instrument_id[3:]+r'(?!\d)',unicodedata.normalize('NFKC',first_page)):
            unread.append(dict(article_code=notice.article_code,reason='no_verified_issuer_code_on_first_page'));continue
        for event in risk_status_events(content,notice.notice_date):
            if not event['controlling_for_document_day']:
                superseded.append(dict(instrument_id=notice.instrument_id,article_code=notice.article_code,notice_date=notice.notice_date,**event));continue
            events.append(dict(instrument_id=notice.instrument_id,article_code=notice.article_code,
                notice_date=notice.notice_date,pdf_url=meta.pdf_url,pdf_sha256=meta.pdf_sha256,text_sha256=meta.text_sha256,
                document_format=fmt,document_sha256=original_sha,document_url=getattr(meta,'document_url',meta.pdf_url),
                source_root=str(root),contemporaneous=notice.notice_date<=event['effective_date'],**event))
    # A closed-market calendar date becomes effective for daily stock flags on
    # the first open session. Preserve the declared date instead of rewriting it.
    calendar=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    sessions=pd.Index(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    for event in events:
        event['declared_effective_date']=event['effective_date']
        if event['effective_date'] not in sessions:
            at=sessions.searchsorted(event['effective_date'])
            if at>=len(sessions):continue
            event['effective_date']=str(sessions[at]);event['calendar_date_mapped_to_first_open']=True
        else:event['calendar_date_mapped_to_first_open']=False
        event['contemporaneous']=event['notice_date']<=event['effective_date']
    parsed=pd.DataFrame(events).drop_duplicates(['instrument_id','effective_date','is_st','article_code'])
    pd.DataFrame(superseded).to_csv(output/'superseded_within_document_events.csv',index=False)
    parsed.to_csv(output/'parsed_events.csv',index=False);pd.DataFrame(unread).to_csv(output/'unread_or_unverified_documents.csv',index=False)
    paired=transitions.merge(parsed,left_on=['instrument_id','trade_date'],right_on=['instrument_id','effective_date'],
        suffixes=('_native','_document'),how='left')
    rows=[]
    for (code,day),group in paired.groupby(['instrument_id','trade_date']):
        expected=int(group.is_st_native.iloc[0]);valid=group.loc[group.article_code.notna()&group.contemporaneous.eq(True)]
        event_records=[dict(notice_date=r.notice_date,is_st=int(r.is_st_document)) for r in valid.itertuples(index=False)]
        values,latest=latest_contemporaneous_states(event_records,day)
        state='CONTEMPORANEOUSLY_CORROBORATED' if values=={expected} else ('CONFLICT_REQUIRES_REVIEW' if values else 'NO_CONTEMPORANEOUS_CERTIFICATE')
        rows.append(dict(instrument_id=code,trade_date=day,native_is_st=expected,status=state,
            matching_documents=int((valid.is_st_document.eq(expected)&valid.notice_date.eq(latest)).sum()),
            conflicting_documents=int((valid.is_st_document.ne(expected)&valid.notice_date.eq(latest)).sum()),
            latest_controlling_notice_date=latest,superseded_documents=int(valid.notice_date.ne(latest).sum()),
            retrospective_only_documents=int((group.article_code.notna()&~group.contemporaneous.eq(True)).sum())))
    result=pd.DataFrame(rows);result.to_csv(output/'transition_decisions.csv',index=False)
    paired.to_csv(output/'all_transition_document_pairs.csv',index=False)
    write(output/'summary.json',dict(scope='historical_risk_warning_effective_dates_data_quality_only',transitions=len(result),
        decisions=result.status.value_counts().to_dict(),unread_or_unverified_pdfs=len(unread),
        automatic_status_overrides=0,original_status_preserved=True,new_fits=0,new_backtests=0,
        parser_sha256=PARSER_SHA_AT_IMPORT,
        source_manifest_sha256=digest(source/'manifest.json'),
        supplemental_manifests={str(p):digest(p/'manifest.json') for p in supplements},source_code_sha256=SOURCE_SHA_AT_IMPORT))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print(result.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--supplement',type=Path,action='append',default=[])
    a=p.parse_args();run(a.source,a.output,a.supplement)
