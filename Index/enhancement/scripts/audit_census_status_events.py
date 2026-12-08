"""Cross-check independent implementation notices against every native status day."""
import argparse
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_risk_status import risk_status_events,latest_contemporaneous_states,continuing_status_observation,non_effective_status_notice
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.sources import digest
from index_build.announcement_text import notice_lifecycle,status_notice_exclusion
from index_paths import WORKSPACE

PARSER_SHA=digest(Path(__import__('index_build.history_risk_status',fromlist=['x']).__file__))


def run(source,candidate,output,supplements=(),reserved_market=None,authorization=None,alternate_originals=(),official_dates=None):
    if output.exists():raise ValueError('Use a fresh independent status-event audit')
    validate_files(source);output.mkdir(parents=True)
    notices=pd.read_csv(source/'notices.csv');cache={};events=[];unread=[];other=[];no_event=[];cancelled=[];excluded=[];continuing=[];non_effective=[]
    replacements=[];alternate_notices=[];alternate_uses=[];contexts={};superseded=[]
    for root in alternate_originals:
        validate_files(root);extra=pd.read_csv(root/'notices.csv');extra['alternate_root']=str(root);alternate_notices.append(extra)
    alternate=pd.concat(alternate_notices,ignore_index=True) if alternate_notices else pd.DataFrame()
    for extra in supplements:
        validate_files(extra)
        if (extra/'notices.csv').exists():new=pd.read_csv(extra/'notices.csv')
        else:
            available=pd.read_csv(extra/'document_receipts.csv')
            new=notices.loc[notices.article_code.isin(available.loc[available.status.eq('CAPTURED'),'article_code'])].copy()
            if new.empty:raise ValueError('Document overlay has no matching notice identity')
        new['source_root']=str(extra)
        for n in new.itertuples(index=False):
            old=notices.loc[notices.instrument_id.eq(n.instrument_id)&notices.article_code.eq(n.article_code)]
            for prior in old.itertuples(index=False):
                replacements.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,
                    previous_source_root=prior.source_root if isinstance(prior.source_root,str) else str(source),
                    selected_source_root=str(extra),selection_basis='explicit_original_source_overlay_all_prior_bytes_retained'))
        notices=pd.concat([notices,new],ignore_index=True).drop_duplicates(['instrument_id','article_code'],keep='last')
    for n in notices.itertuples(index=False):
        if notice_lifecycle(n.title)=='CANCELLED':
            cancelled.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,notice_date=n.notice_date,title=n.title,reason='explicitly_cancelled_original_retained_not_admitted'));continue
        exclusion=status_notice_exclusion(n.title)
        if exclusion:
            excluded.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,title=n.title,reason=exclusion));continue
        root=Path(n.source_root) if isinstance(n.source_root,str) else source
        if root not in cache:cache[root]=pd.read_csv(root/'document_receipts.csv').set_index('article_code')
        receipts=cache[root];source_article=n.article_code;used_alternate=False
        if n.article_code not in receipts.index or receipts.loc[n.article_code,'status']!='CAPTURED':
            choices=alternate.loc[alternate.instrument_id.eq(n.instrument_id)&alternate.notice_date.eq(n.notice_date)] if len(alternate) else pd.DataFrame()
            # Match independent metadata only, never the candidate's ST value.
            same_action=(len(choices)==1 and ('撤销' in choices.iloc[0].title)==('撤销' in n.title) and
                any(term in n.title and term in choices.iloc[0].title for term in ['退市风险警示','其他风险警示','特别处理']))
            if same_action:
                selected=choices.iloc[0];root=Path(selected.alternate_root);source_article=selected.article_code
                if root not in cache:cache[root]=pd.read_csv(root/'document_receipts.csv').set_index('article_code')
                receipts=cache[root]
                if source_article in receipts.index and receipts.loc[source_article,'status']=='CAPTURED':
                    used_alternate=True;alternate_use=dict(instrument_id=n.instrument_id,notice_date=n.notice_date,
                        unavailable_original_article=n.article_code,unavailable_original_url=n.document_url,
                        alternative_source_article=source_article,alternative_source_root=str(root),
                        basis='same_issuer_same_publication_date_compatible_action_metadata_then_original_identity_check',
                        original_CNI_bytes_retrieved=False,same_file_identity_claimed=False)
            if not used_alternate:
                unread.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,reason='original_not_captured'));continue
        m=receipts.loc[source_article];relative=m.get('document_path');relative=relative if isinstance(relative,str) else f'pdf/{source_article}.pdf'
        sha=m.get('document_sha256');sha=sha if isinstance(sha,str) else m.pdf_sha256
        original=root/relative;text=root/'text'/f'{source_article}.txt'
        if digest(original)!=sha or digest(text)!=m.text_sha256:raise ValueError('Changed source bulletin')
        content=text.read_text();first=unicodedata.normalize('NFKC',content.split('\f',1)[0])
        if not re.search(r'(?<!\d)'+n.instrument_id[3:]+r'(?!\d)',first):
            unread.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,reason='no_verified_issuer_code_on_first_page'));continue
        if used_alternate:alternate_uses.append(alternate_use)
        compact=re.sub(r'\s+','',unicodedata.normalize('NFKC',content))
        number=re.search(r'公告编号[:：]?(?:临[-－]?)?(\d{4}[-－]\d+)',re.sub(r'\s+','',first))
        contexts[(n.instrument_id,n.article_code)]=dict(body=compact,notice_date=n.notice_date,title=n.title,
            announcement_no=number[1].replace('－','-') if number else None,document_sha256=sha,text_sha256=m.text_sha256)
        all_interpretations=risk_status_events(content,n.notice_date)
        parsed=[p for p in all_interpretations if p['controlling_for_document_day']]
        superseded.extend(dict(instrument_id=n.instrument_id,article_code=n.article_code,notice_date=n.notice_date,
            document_sha256=sha,text_sha256=m.text_sha256,**p) for p in all_interpretations if not p['controlling_for_document_day'])
        if not parsed:
            observation=continuing_status_observation(content,n.title,n.notice_date)
            if observation:
                continuing.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,document_sha256=sha,text_sha256=m.text_sha256,**observation))
            else:
                classified=non_effective_status_notice(n.title,content)
                if classified:non_effective.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,title=n.title,reason=classified,
                    document_sha256=sha,text_sha256=m.text_sha256,risk_state_value_inferred=False))
                else:no_event.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,title=n.title,reason='no_unconditional_effective_event_parsed'))
        for p in parsed:
            r=dict(instrument_id=n.instrument_id,article_code=n.article_code,source_article_code=source_article,used_alternate_issuer_original=used_alternate,
                notice_date=n.notice_date,source_root=str(root),document_url=m.get('document_url',n.document_url) if used_alternate else n.document_url,document_sha256=sha,text_sha256=m.text_sha256,**p)
            distance=(pd.Timestamp(p['effective_date'])-pd.Timestamp(n.notice_date)).days
            # Retrospective facts remain in their own ledger. This comparison
            # uses contemporaneous implementation notices, not annual-report dates.
            (events if 0<=distance<=14 else other).append(r)
    # A halt-only addendum or an explanatory supplement can refer to a dated
    # original already in this independent census. Require its exact issuer
    # announcement number and a uniquely declared effective event. No candidate
    # flag supplies the reference, date or state.
    linked=[];retrospective_links=[];pending=[]
    for r in no_event:
        key=(r['instrument_id'],r['article_code']);context=contexts[key];body=context['body']
        references=set(re.findall(r'(?:详见公司|公告编号[:：]?)(\d{4}[-－]\d+)',body))
        references={v.replace('－','-') for v in references if v.replace('－','-')!=context['announcement_no']}
        supplement=('补充' in r['title'] or ('停牌' in r['title'] and '风险警示' in r['title']))
        anchors=[]
        if supplement and references:
            for (code,article),c in contexts.items():
                if code!=r['instrument_id'] or c['announcement_no'] not in references:continue
                distance=(pd.Timestamp(context['notice_date'])-pd.Timestamp(c['notice_date'])).days
                if not 0<=distance<=14:continue
                anchors.extend(e for e in events if e['instrument_id']==code and e['article_code']==article and e['is_st']==1)
        anchor_dates={e['effective_date'] for e in anchors}
        if len(anchor_dates)==1:
            linked.append(dict(**r,referenced_announcement_numbers=';'.join(sorted(references)),
                anchor_article_codes=';'.join(sorted({e['article_code'] for e in anchors})),effective_date=next(iter(anchor_dates)),is_st=1,
                source_document_sha256=context['document_sha256'],anchor_document_sha256=';'.join(sorted({e['document_sha256'] for e in anchors})),
                basis='supplement_exactly_identifies_verified_dated_issuer_implementation_original',new_effective_date_inferred=False));continue
        # An undated current implementation can be factually dated by a later
        # issuer's explicit history. Keep its later availability visible; it is
        # never promoted to proof of a decision-day signal or historical receipt.
        present=bool(re.search(r'公司股票(?:交易)?(?:实行|实施)["“]?退市风险警示',body))
        later=[e for e in other if e['instrument_id']==r['instrument_id'] and e['effective_date']==context['notice_date'] and
            e['is_st']==1 and e['notice_date']>context['notice_date']]
        if present and later:
            retrospective_links.append(dict(**r,effective_date=context['notice_date'],is_st=1,
                source_document_sha256=context['document_sha256'],anchor_article_codes=';'.join(sorted({e['article_code'] for e in later})),
                anchor_available_dates=';'.join(sorted({e['notice_date'] for e in later})),
                anchor_document_sha256=';'.join(sorted({e['document_sha256'] for e in later})),
                basis='undated_current_notice_corroborated_by_later_explicit_issuer_history',
                contemporaneous_effective_date_receipt_proved=False,may_use_as_contemporaneous_signal_proof=False));continue
        pending.append(r)
    no_event=pending
    pd.DataFrame(linked).to_csv(output/'supplement_implementation_dependencies.csv',index=False)
    pd.DataFrame(retrospective_links).to_csv(output/'undated_notice_retrospective_date_evidence.csv',index=False)
    e=pd.DataFrame(events);e.to_csv(output/'parsed_contemporaneous_events.csv',index=False)
    original_event_dates=len(e[['instrument_id','effective_date']].drop_duplicates());date_adjudications=[]
    if official_dates:
        from index_build.history_status_dates import adjudicate_exchange_effective_dates
        validate_files(official_dates);official_meta=json.loads((official_dates/'summary.json').read_text())
        bindings=official_meta.get('source_manifests') or {official_meta['source_root']:official_meta['source_manifest_sha256']}
        for source_path,sha in bindings.items():
            original_root=Path(source_path);validate_files(original_root)
            if digest(original_root/'manifest.json')!=sha:raise ValueError('Official status-date originals changed')
        proofs=pd.read_csv(official_dates/'official_effective_date_adjudications.csv')
        revised,date_adjudications=adjudicate_exchange_effective_dates(events,proofs.to_dict('records'))
        e=pd.DataFrame(revised);e.to_csv(output/'events_after_explicit_exchange_date_review.csv',index=False)
        (output/'source_code').mkdir()
        for path in [Path(__file__),Path(__import__('index_build.history_status_dates',fromlist=['x']).__file__)]:
            (output/'source_code'/path.name).write_bytes(path.read_bytes())
    pd.DataFrame(date_adjudications).to_csv(output/'explicit_exchange_date_adjudications.csv',index=False)
    pd.DataFrame(other).to_csv(output/'retrospective_or_distant_event_dates.csv',index=False)
    pd.DataFrame(unread).to_csv(output/'unread_or_unverified.csv',index=False)
    pd.DataFrame(no_event).to_csv(output/'no_effective_event_parsed.csv',index=False)
    pd.DataFrame(excluded).to_csv(output/'non_stock_status_originals_excluded.csv',index=False)
    pd.DataFrame(non_effective).to_csv(output/'non_effective_notices.csv',index=False)
    pd.DataFrame(cancelled).to_csv(output/'cancelled_source_versions.csv',index=False)
    pd.DataFrame(superseded).to_csv(output/'superseded_in_document_event_interpretations.csv',index=False)
    pd.DataFrame(replacements).to_csv(output/'source_version_overlays.csv',index=False)
    pd.DataFrame(alternate_uses).to_csv(output/'unavailable_originals_with_alternate_issuer_evidence.csv',index=False)
    h=pd.read_parquet(candidate/'history.parquet',columns=['instrument_id','trade_date','is_st','observed_trade','trade_status'])
    reserved_status_rows=0
    if reserved_market:
        if authorization is None:raise ValueError('Explicit reserved status-QA permission required')
        permission=json.loads(authorization.read_text());last=e.effective_date.max()
        authorized_quality_historical_rows('{"rows":[]}',['rows'],'2025-01-01',max('2025-01-01',last),permission)
        needed=e.loc[e.effective_date.ge('2025-01-01')]
        parts=[]
        for year in needed.effective_date.str[:4].unique():
            p=reserved_market/f'year={year}/data.parquet'
            parts.append(pd.read_parquet(p,columns=['instrument_id','trade_date','is_st','observed_trade','trade_status'],
                filters=[('instrument_id','in',needed.instrument_id.unique().tolist()),('trade_date','<=',pd.Timestamp(last))]))
        if parts:
            reserved_rows=pd.concat(parts,ignore_index=True);reserved_status_rows=len(reserved_rows);h=pd.concat([h,reserved_rows],ignore_index=True)
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    calendar=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    days=pd.Index(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    for r in [*linked,*retrospective_links]:
        at=days.searchsorted(r['effective_date']);day=str(days[at]) if at<len(days) else None
        key=(r['instrument_id'],day);actual=h.loc[key] if key in h.index else None
        r.update(first_open_effective_date=day,native_is_st=int(actual.is_st) if actual is not None else None,
            status='OUTSIDE_NATIVE_COVERAGE' if actual is None else 'MATCH' if int(actual.is_st)==r['is_st'] else 'NATIVE_STATUS_MISMATCH')
    pd.DataFrame(linked).to_csv(output/'supplement_implementation_dependencies.csv',index=False)
    pd.DataFrame(retrospective_links).to_csv(output/'undated_notice_retrospective_date_evidence.csv',index=False)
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
    for r in continuing:
        at=days.searchsorted(r['observation_date']);day=str(days[at]) if at<len(days) else None
        key=(r['instrument_id'],day);actual=h.loc[key] if key in h.index else None
        r.update(first_open_observation_date=day,native_is_st=int(actual.is_st) if actual is not None else None,
            status='OUTSIDE_NATIVE_COVERAGE' if actual is None else 'MATCH' if actual.is_st==r['is_st'] else 'NATIVE_STATUS_MISMATCH')
    pd.DataFrame(continuing).to_csv(output/'existing_status_observations.csv',index=False)
    write(output/'summary.json',dict(scope='independent_exchange_wide_ST_event_comparison_with_explicit_source_date_roles',selected_notices=len(notices),
        original_unadjudicated_event_dates=original_event_dates,
        source_date_cases_adjudicated=len({(r['instrument_id'],r['original_effective_date']) for r in date_adjudications}),
        explicit_exchange_date_cases_adjudicated=len({(r['instrument_id'],r['original_effective_date']) for r in date_adjudications if not any(t in r['source_tables'] for t in ['historical_exchange_rule_and_explicit_issuer_schedule','later_issuer_explicit_implementation_and_original_schedule'])}),
        historical_rule_date_cases_adjudicated=len({(r['instrument_id'],r['original_effective_date']) for r in date_adjudications if 'historical_exchange_rule_and_explicit_issuer_schedule' in r['source_tables']}),
        later_issuer_date_cases_adjudicated=len({(r['instrument_id'],r['original_effective_date']) for r in date_adjudications if 'later_issuer_explicit_implementation_and_original_schedule' in r['source_tables']}),
        date_adjudication_is_not_contemporaneous_signal_proof=True,
        date_adjudication_helper_sha256=digest(Path(__import__('index_build.history_status_dates',fromlist=['x']).__file__)) if official_dates else None,
        contemporaneous_event_dates=len(d),decisions=d.status.value_counts().to_dict(),unread_or_unverified_documents=len(unread),
        no_effective_event_parsed=len(no_event),parser_sha256=PARSER_SHA,source_code_sha256=digest(Path(__file__)),
        supplements_linked_to_exact_dated_implementation_original=len(linked),
        undated_notices_with_later_explicit_issuer_date_evidence=len(retrospective_links),
        retrospective_date_links_are_not_contemporaneous_signal_proof=True,
        linked_document_fact_state_decisions=pd.Series([r['status'] for r in [*linked,*retrospective_links]],dtype=str).value_counts().to_dict(),
        superseded_interpretations_retained=len(superseded),
        superseded_internal_table_label_interpretations=sum(bool(r.get('source_internal_table_label_superseded')) for r in superseded),
        cancelled_source_versions_excluded=len(cancelled),
        non_stock_status_originals_excluded=len(excluded),non_stock_exclusion_reasons=pd.Series([r['reason'] for r in excluded],dtype=str).value_counts().to_dict(),
        continuing_state_observations=len(continuing),continuing_state_decisions=pd.Series([r['status'] for r in continuing],dtype=str).value_counts().to_dict(),
        non_effective_notices_classified=len(non_effective),non_effective_notice_categories=pd.Series([r['reason'] for r in non_effective],dtype=str).value_counts().to_dict(),
        unavailable_originals_crosschecked_with_alternate_issuer_evidence=len(alternate_uses),
        authorized_reserved_status_rows_decoded=reserved_status_rows,authorization_sha256=digest(authorization) if authorization else None,
        reserved_market_manifest_sha256=digest(reserved_market/'manifest.json') if reserved_market else None,
        candidate_history_sha256=digest(candidate/'history.parquet'),global_status_completeness_certified=False,new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_manifest_sha256=digest(source/'manifest.json'),
        official_effective_dates_manifest_sha256=digest(official_dates/'manifest.json') if official_dates else None,
        supplemental_source_manifests={str(p):digest(p/'manifest.json') for p in supplements},
        alternate_source_manifests={str(p):digest(p/'manifest.json') for p in alternate_originals},files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Independent ST event comparison',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','candidate','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--supplement',type=Path,action='append',default=[])
    p.add_argument('--reserved-market',type=Path);p.add_argument('--authorization',type=Path)
    p.add_argument('--alternate-original-source',type=Path,action='append',default=[])
    p.add_argument('--official-effective-dates',type=Path)
    a=p.parse_args();run(a.source,a.candidate,a.output,a.supplement,a.reserved_market,a.authorization,a.alternate_original_source,a.official_effective_dates)
