"""Cross-check independent implementation notices against every native status day."""
import argparse
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_risk_status import risk_status_events,latest_contemporaneous_states
from index_build.sources import digest
from index_build.announcement_text import notice_lifecycle
from index_paths import WORKSPACE

PARSER_SHA=digest(Path(__import__('index_build.history_risk_status',fromlist=['x']).__file__))


def run(source,candidate,output):
    if output.exists():raise ValueError('Use a fresh independent status-event audit')
    validate_files(source);output.mkdir(parents=True)
    notices=pd.read_csv(source/'notices.csv');cache={};events=[];unread=[];other=[];no_event=[];cancelled=[]
    for n in notices.itertuples(index=False):
        if notice_lifecycle(n.title)=='CANCELLED':
            cancelled.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,notice_date=n.notice_date,title=n.title,reason='explicitly_cancelled_original_retained_not_admitted'));continue
        if (any(v in n.title for v in ['债券','公司债']) and '股票' not in n.title) or any(v in n.title for v in ['评级','中诚信','联合信用']):
            no_event.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,title=n.title,reason='bond_or_third_party_rating_notice_not_stock_status'));continue
        root=Path(n.source_root) if isinstance(n.source_root,str) else source
        if root not in cache:cache[root]=pd.read_csv(root/'document_receipts.csv').set_index('article_code')
        receipts=cache[root]
        if n.article_code not in receipts.index or receipts.loc[n.article_code,'status']!='CAPTURED':
            unread.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,reason='original_not_captured'));continue
        m=receipts.loc[n.article_code];relative=m.get('document_path');relative=relative if isinstance(relative,str) else f'pdf/{n.article_code}.pdf'
        sha=m.get('document_sha256');sha=sha if isinstance(sha,str) else m.pdf_sha256
        original=root/relative;text=root/'text'/f'{n.article_code}.txt'
        if digest(original)!=sha or digest(text)!=m.text_sha256:raise ValueError('Changed source bulletin')
        content=text.read_text();first=unicodedata.normalize('NFKC',content.split('\f',1)[0])
        if not re.search(r'(?<!\d)'+n.instrument_id[3:]+r'(?!\d)',first):
            unread.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,reason='no_verified_issuer_code_on_first_page'));continue
        parsed=[p for p in risk_status_events(content,n.notice_date) if p['controlling_for_document_day']]
        if not parsed:no_event.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,title=n.title,reason='no_unconditional_effective_event_parsed'))
        for p in parsed:
            r=dict(instrument_id=n.instrument_id,article_code=n.article_code,notice_date=n.notice_date,source_root=str(root),document_url=n.document_url,document_sha256=sha,text_sha256=m.text_sha256,**p)
            distance=(pd.Timestamp(p['effective_date'])-pd.Timestamp(n.notice_date)).days
            # Retrospective facts remain in their own ledger. This comparison
            # uses contemporaneous implementation notices, not annual-report dates.
            (events if 0<=distance<=14 else other).append(r)
    e=pd.DataFrame(events);e.to_csv(output/'parsed_contemporaneous_events.csv',index=False)
    pd.DataFrame(other).to_csv(output/'retrospective_or_distant_event_dates.csv',index=False)
    pd.DataFrame(unread).to_csv(output/'unread_or_unverified.csv',index=False)
    pd.DataFrame(no_event).to_csv(output/'no_effective_event_parsed.csv',index=False)
    pd.DataFrame(cancelled).to_csv(output/'cancelled_source_versions.csv',index=False)
    h=pd.read_parquet(candidate/'history.parquet',columns=['instrument_id','trade_date','is_st','observed_trade','trade_status'])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    calendar=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    days=pd.Index(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    rows=[]
    for (code,declared),group in e.groupby(['instrument_id','effective_date']):
        state,latest=latest_contemporaneous_states(group.to_dict('records'),declared)
        at=days.searchsorted(declared)
        if at>=len(days):continue
        day=str(days[at]);key=(code,day)
        actual=h.loc[key] if key in h.index else None
        status='CONFLICTING_SOURCE_STATES' if len(state)!=1 else 'OUTSIDE_NATIVE_COVERAGE' if actual is None else 'MATCH' if int(actual.is_st) in state else 'NATIVE_STATUS_MISMATCH'
        rows.append(dict(instrument_id=code,declared_effective_date=declared,first_open_effective_date=day,
            document_is_st=next(iter(state)) if len(state)==1 else None,native_is_st=int(actual.is_st) if actual is not None else None,
            native_observed_trade=bool(actual.observed_trade) if actual is not None else None,
            latest_controlling_notice_date=latest,article_codes=','.join(group.loc[group.notice_date.eq(latest),'article_code'].unique()),status=status))
    d=pd.DataFrame(rows);d.to_csv(output/'independent_event_comparison.csv',index=False)
    d.loc[~d.status.eq('MATCH')].to_csv(output/'cases_requiring_review.csv',index=False)
    write(output/'summary.json',dict(scope='independent_exchange_wide_contemporaneous_ST_event_comparison',selected_notices=len(notices),
        contemporaneous_event_dates=len(d),decisions=d.status.value_counts().to_dict(),unread_or_unverified_documents=len(unread),
        no_effective_event_parsed=len(no_event),parser_sha256=PARSER_SHA,source_code_sha256=digest(Path(__file__)),
        cancelled_source_versions_excluded=len(cancelled),
        candidate_history_sha256=digest(candidate/'history.parquet'),global_status_completeness_certified=False,new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_manifest_sha256=digest(source/'manifest.json'),files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Independent ST event comparison',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','candidate','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.source,a.candidate,a.output)
