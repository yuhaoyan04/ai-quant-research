"""Find original issuer price statements without selecting vendor-agreeing values."""
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_paths import WORKSPACE
from index_build.history_action_terms import implementation_dates
from index_build.history_primary_levels import explicit_reference_levels, source_levels_at_tick
from index_build.history_reference_dates import explicit_quote_reference_dates,reference_dates_in_window
from index_build.sources import digest
from index_build.announcement_text import notice_lifecycle
from index_build.history_reference_corrections import reference_price_correction

HELPER_SHA=digest(Path(__import__('index_build.history_primary_levels',fromlist=['x']).__file__))
DATE_HELPER_SHA=digest(Path(__import__('index_build.history_action_terms',fromlist=['x']).__file__))


def run(remaining,cninfo,external,external_texts,output,action_inventory=None,additional_sources=()):
    if output.exists():raise ValueError('Use a fresh unfiltered primary-level audit')
    for root in [remaining,cninfo,external,external_texts,*additional_sources]:validate_files(root)
    u=pd.read_csv(remaining/'remaining_unproved_connections.csv',float_precision='round_trip')
    inventory=None
    if action_inventory:
        validate_files(action_inventory.parent)
        inventory=pd.read_csv(action_inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
        info=json.loads((action_inventory.parent/'summary.json').read_text())
        if info['candidate_history_sha256']!=json.loads((remaining/'summary.json').read_text())['candidate_history_sha256']:
            raise ValueError('Historical event-window inventory belongs to another candidate')
        if len(inventory)!=len(u) or set(inventory.index)!=set(u[['instrument_id','trade_date']].itertuples(index=False,name=None)):
            raise ValueError('Historical event-window inventory has different keys')
    if not u.trade_date.lt('2025-01-01').all():raise ValueError('Pre2025 repair inventory required')
    sys.path.insert(0,str(WORKSPACE/'A-Share/src'))
    from quant_research.differential_actions import ex_dates
    output.mkdir(parents=True);statements=[];reviews=[];documents={};source_counts={};correction_links=[];excluded_versions=[]
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_primary_levels',fromlist=['x']).__file__),
                 Path(__import__('index_build.history_action_terms',fromlist=['x']).__file__),
                 Path(__import__('quant_research.differential_actions',fromlist=['x']).__file__),
                 Path(__import__('index_build.history_reference_dates',fromlist=['x']).__file__),
                 Path(__import__('index_build.history_reference_corrections',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    archives=[(root,pd.read_csv(root/'notices.csv'),pd.read_csv(root/'document_receipts.csv').set_index('article_code')) for root in [cninfo,external,*additional_sources]]
    def original(root,article,receipt):
        key=(str(root),article)
        if key not in documents:
            pdf=root/'pdf'/f'{article}.pdf'
            if digest(pdf)!=receipt.pdf_sha256:raise ValueError('Changed original issuer PDF')
            ordinary=root/'text'/f'{article}.txt';alternative=external_texts/f'{article}.txt'
            text=alternative if root==external and alternative.exists() else ordinary
            documents[key]=(text.read_text(),digest(text),receipt.pdf_sha256,str(text))
        return documents[key]
    memos={}
    for root,notices,receipts in archives:
        for n in notices.loc[notices.title.str.contains('更正公告')].itertuples(index=False):
            if n.article_code not in receipts.index or receipts.loc[n.article_code].status!='CAPTURED' or notice_lifecycle(n.title)=='CANCELLED':continue
            body,text_sha,pdf_sha,_=original(root,n.article_code,receipts.loc[n.article_code])
            memos.setdefault((n.instrument_id,n.trade_date),[]).append(dict(article_code=n.article_code,notice_date=n.notice_date,
                body=body,pdf_sha256=pdf_sha,text_sha256=text_sha))
    for root,notices,receipts in archives:
        source_counts[str(root)]=len(notices)
        for r in u.itertuples(index=False):
            selected=notices.loc[notices.instrument_id.eq(r.instrument_id)&notices.trade_date.eq(r.trade_date)&notices.notice_date.le(r.trade_date)]
            for n in selected.itertuples(index=False):
                if n.article_code not in receipts.index or receipts.loc[n.article_code,'status']!='CAPTURED':continue
                if notice_lifecycle(n.title)=='CANCELLED' or '更正公告' in n.title:
                    excluded_versions.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,article_code=n.article_code,
                        title=n.title,reason='cancelled_version_or_nonstandalone_correction_memo',original_preserved=True));continue
                receipt=receipts.loc[n.article_code];key=(str(root),n.article_code)
                body,text_sha,pdf_sha,text_path=original(root,n.article_code,receipt)
                corrections=[]
                for memo in memos.get((r.instrument_id,r.trade_date),[]):
                    if not n.notice_date<=memo['notice_date']<=r.trade_date:continue
                    try:fact=reference_price_correction(body,memo['body'],r.instrument_id)
                    except ValueError:continue
                    if fact['original_publication_date']!=n.notice_date:raise ValueError('Correction cites a different original publication date')
                    link=dict(instrument_id=r.instrument_id,trade_date=r.trade_date,original_article=n.article_code,
                        correction_article=memo['article_code'],original_document_sha256=pdf_sha,
                        correction_document_sha256=memo['pdf_sha256'],correction_text_sha256=memo['text_sha256'],
                        correction_notice_date=memo['notice_date'],may_use_as_contemporaneous_download_receipt=False,**fact)
                    correction_links.append(link);corrections.append(link)
                first=unicodedata.normalize('NFKC',body.split('\f',1)[0])
                if not re.search(r'(?<!\d)'+r.instrument_id[3:]+r'(?!\d)',first):continue
                # Dates come from the source only; no native ST flag or price
                # similarity supplies a missing implementation date.
                typed=explicit_quote_reference_dates(body)
                source_dates={v['date'] for v in typed if v['unconditional_explicit_date']}
                effective=ex_dates(body)|implementation_dates(body)|source_dates;dated=r.trade_date in effective
                previous=inventory.loc[(r.instrument_id,r.trade_date)].previous_actual_date if inventory is not None else None
                window_dates=sorted(reference_dates_in_window(typed,previous,r.trade_date)) if previous else []
                for level in explicit_reference_levels(body):
                    superseded=[c for c in corrections if '股票恢复上市首日即时行情显示的前收盘价' in level['source_snippet'] and
                        source_levels_at_tick([level])==[c['old_reference_tick']]]
                    if superseded:level=dict(level,unconditional_scalar_statement=False)
                    statements.append(dict(security_id=r.security_id,instrument_id=r.instrument_id,trade_date=r.trade_date,
                        native_pre_close=r.pre_close,article_code=n.article_code,notice_date=n.notice_date,title=n.title,
                        source_original_pdf_sha256=pdf_sha,source_text_sha256=text_sha,text_path=text_path,
                        original_url=receipt.pdf_url,source_effective_dates=';'.join(sorted(effective)),target_date_supported=dated,
                        source_typed_reference_dates_json=json.dumps(typed,ensure_ascii=False),
                        previous_actual_date=previous,source_action_window_dates=';'.join(window_dates),
                        source_window_date_supported=bool(window_dates),
                        scalar_explicit_date_in_action_window=(level['source_explicit_effective_date'] is None or
                            (previous is not None and previous<level['source_explicit_effective_date']<=r.trade_date)),
                        scalar_explicit_date_matches_target=level['source_explicit_effective_date'] in [None,r.trade_date],
                        native_agrees_with_printed_level=abs(r.pre_close-level['explicit_reference'])<=.5*level['printed_quantum']+1e-8,
                        holder_entitlements_certified=False,superseded_by_explicit_original_price_correction=bool(superseded),
                        controlling_correction_articles=';'.join(sorted({c['correction_article'] for c in superseded})),**level))
    f=pd.DataFrame(statements)
    if f.empty:raise ValueError('No explicit primary statements; preserve failed audit')
    f.to_csv(output/'all_explicit_source_statements.csv',index=False)
    pd.DataFrame(correction_links).to_csv(output/'explicit_reference_price_correction_dependencies.csv',index=False)
    pd.DataFrame(excluded_versions).to_csv(output/'nonstandalone_or_cancelled_source_versions.csv',index=False)
    for r in u.itertuples(index=False):
        scope=(f.source_window_date_supported&f.scalar_explicit_date_in_action_window) if inventory is not None else (f.target_date_supported&f.scalar_explicit_date_matches_target)
        g=f.loc[f.security_id.eq(r.security_id)&f.trade_date.eq(r.trade_date)&scope&f.unconditional_scalar_statement]
        values=sorted(g.explicit_reference.unique());ticks=source_levels_at_tick(g.to_dict('records'));status='NO_UNAMBIGUOUS_DATED_SCALAR_LEVEL'
        if len(ticks)==1:status='DATED_PRIMARY_LEVEL_AGREES_WITH_NATIVE' if abs(float(ticks[0])-r.pre_close)<=1e-8 else 'DATED_PRIMARY_LEVEL_DIFFERS_FROM_NATIVE_REQUIRES_REVIEW'
        elif len(values)>1:status='MULTIPLE_DATED_PRIMARY_LEVELS_REQUIRE_VERSION_REVIEW'
        reviews.append(dict(security_id=r.security_id,instrument_id=r.instrument_id,trade_date=r.trade_date,status=status,
            native_pre_close=r.pre_close,unique_primary_levels=';'.join(map(str,values)),unique_primary_cent_levels=';'.join(ticks),eligible_documents=g.article_code.nunique(),
            automatic_reference_admission=False,holder_entitlements_certified=False))
    d=pd.DataFrame(reviews);d.to_csv(output/'connection_decisions.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_unfiltered_primary_scalar_reference_inventory_only',connections=len(d),statements=len(f),statuses=d.status.value_counts().to_dict(),
        native_equality_not_used_to_select_source_statements=True,originals_changed=0,automatic_reference_overrides=0,
        actual_holder_entitlements_not_inferred_from_price=True,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        explicit_price_correction_dependencies=len(correction_links),
        source_manifests={str(p):digest(p/'manifest.json') for p in [remaining,cninfo,external,external_texts,*additional_sources]},source_code_sha256=digest(Path(__file__)),
        action_inventory_sha256=digest(action_inventory) if action_inventory else None,
        source_date_scope='typed_reference_event_window_between_actual_quotes' if action_inventory else 'exact_target_date',
        typed_reference_date_parser_sha256=digest(Path(__import__('index_build.history_reference_dates',fromlist=['x']).__file__)),
        scalar_parser_sha256=HELPER_SHA,effective_date_parser_sha256=DATE_HELPER_SHA,
        ex_date_parser_sha256=digest(Path(__import__('quant_research.differential_actions',fromlist=['x']).__file__)),price_tick='0.01'))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Unfiltered primary reference statements',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['remaining','cninfo','external','external-texts','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--action-inventory',type=Path)
    p.add_argument('--additional-source',type=Path,action='append',default=[])
    a=p.parse_args();run(a.remaining,a.cninfo,a.external,a.external_texts,a.output,a.action_inventory,a.additional_source)
