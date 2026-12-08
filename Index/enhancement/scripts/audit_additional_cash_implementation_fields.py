"""Corroborate incomplete ordinary cash fields with captured issuer originals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_cash_notices import ordinary_cash_implementation,comparable_cash_fields,corrected_cash_payment_versions
from index_build.history_distributions import reconcile_distribution_observations,closed_per_ten_plan
from index_build.sources import digest

PARSER_SHA=digest(Path(__import__('index_build.history_cash_notices',fromlist=['x']).__file__))
RECONCILER_SHA=digest(Path(__import__('index_build.history_distributions',fromlist=['x']).__file__))


def read_lines(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(base,observations,originals,authorization,output,supplements=(),text_variant=None):
    if output.exists():raise ValueError('Use fresh cash-only evidence output')
    roots=[base,observations,originals,*supplements]+([text_variant] if text_variant else [])
    for root in roots:validate_files(root)
    connections=pd.read_csv(base/'connection_decisions.csv',float_precision='round_trip')
    targets=connections.loc[connections.status.eq('SOURCE_FIELDS_OR_DATES_REQUIRE_REVIEW')]
    authorized_quality_historical_rows('{"rows":[]}',['rows'],targets.trade_date.min(),targets.trade_date.max(),json.loads(authorization.read_text()))
    needed=defaultdict(set)
    base_events=read_lines(base/'event_fields.jsonl')
    for r in targets.itertuples(index=False):
        for e in base_events:
            if e['instrument_id']==r.instrument_id and r.previous_actual_date<e['ex_date']<=r.trade_date and not e['complete_dated_fields']:
                needed[r.instrument_id].add(e['ex_date'])
    native=defaultdict(list)
    for r in read_lines(observations/'source_observations.jsonl'):
        if r['ex_date'] in needed.get(r['instrument_id'],set()):native[(r['instrument_id'],r['ex_date'])].append(r)
    all_notices=[];all_receipts={}
    for root in [originals,*supplements]:
        n=pd.read_csv(root/'notices.csv');n['source_root']=str(root);all_notices.append(n)
        all_receipts[str(root)]=pd.read_csv(root/'document_receipts.csv').set_index('article_code')
    notices=pd.concat(all_notices,ignore_index=True)
    variants=pd.read_csv(text_variant/'document_receipts.csv').set_index('article_code') if text_variant else None
    output.mkdir(parents=True);primary=defaultdict(list);documents=[];cache={};corrections=defaultdict(list);superseded=[]
    (output/'source_code').mkdir()
    for module in [Path(__file__),Path(__import__('index_build.history_cash_notices',fromlist=['x']).__file__),Path(__import__('index_build.history_distributions',fromlist=['x']).__file__)]:
        (output/'source_code'/module.name).write_bytes(module.read_bytes())
    for n in notices.drop_duplicates(['instrument_id','article_code']).itertuples(index=False):
        if n.instrument_id not in needed or not any(t in n.title for t in ['权益分派实施','权益分配实施','利润分配实施','分红派息实施','特别分红实施']):continue
        if n.notice_date>max(needed[n.instrument_id]):continue
        receipt=all_receipts[n.source_root].loc[n.article_code];root=Path(n.source_root)
        if receipt.status!='CAPTURED':continue
        pdf=root/'pdf'/f'{n.article_code}.pdf';text=root/'text'/f'{n.article_code}.txt'
        if n.article_code not in cache:
            if digest(pdf)!=receipt.document_sha256 or digest(text)!=receipt.text_sha256:raise ValueError('Issuer original changed')
            cache[n.article_code]=text.read_text()
        body=cache[n.article_code]
        identity=bool(re.search(r'(?<!\d)'+n.instrument_id[3:]+r'(?!\d)',body.split('\f',1)[0]))
        if identity and '更正公告' in n.title:corrections[n.instrument_id].append(dict(body=body,article_code=n.article_code,notice_date=n.notice_date))
        result=ordinary_cash_implementation(body) if identity else None
        selected_text_sha=receipt.text_sha256
        if identity and variants is not None and n.article_code in variants.index and variants.loc[n.article_code,'status']=='CAPTURED':
            v=variants.loc[n.article_code];raw_path=text_variant/'text'/f'{n.article_code}.txt'
            if v.document_sha256!=receipt.document_sha256 or digest(raw_path)!=v.text_sha256:raise ValueError('Text variant changed original identity')
            alternate=ordinary_cash_implementation(raw_path.read_text())
            if alternate is not None:
                if result is not None and comparable_cash_fields(result)!=comparable_cash_fields(alternate):result=None
                else:result=alternate;selected_text_sha=v.text_sha256
        accepted=bool(result and result['ex_date'] in needed[n.instrument_id] and n.notice_date<=result['registration_date'])
        documents.append(dict(instrument_id=n.instrument_id,article_code=n.article_code,notice_date=n.notice_date,title=n.title,
            issuer_code_verified=identity,whole_cash_only_plan_parsed=result is not None,needed_dated_event_matched=accepted,
            pdf_sha256=receipt.document_sha256,text_sha256=receipt.text_sha256,document_url=receipt.document_url))
        if accepted:
            primary[(n.instrument_id,result['ex_date'])].append(dict(result,article_code=n.article_code,
                source_pdf_sha256=receipt.document_sha256,source_text_sha256=selected_text_sha,document_url=receipt.document_url,
                source_notice_title=n.title,notice_date=n.notice_date,
                announcement_no=(re.search(r'公告编号[:：]?\s*(\d{4}-\d+)',body.split('\f',1)[0])[1]
                    if re.search(r'公告编号[:：]?\s*(\d{4}-\d+)',body.split('\f',1)[0]) else None)))
    records=[];decisions=[]
    fields=['cash','stock','reserve','ex_date','registration_date','cash_payment_date']
    for code,days in sorted(needed.items()):
        for day in sorted(days):
            key=(code,day);original,ledger=corrected_cash_payment_versions(primary[key],corrections[code]);status='NO_COMPLETE_DATED_ORDINARY_CASH_ORIGINAL';result=None
            superseded.extend(dict(instrument_id=code,ex_date=day,**r) for r in ledger)
            retained=native[key]
            if ledger:
                old_dates={r['old_payment_date'] for r in ledger};retained=[]
                for r in native[key]:
                    plan=closed_per_ten_plan(r.get('plan',''))
                    current=comparable_cash_fields(original[0])
                    proved_old_copy=(plan is not None and tuple(plan[k] for k in ['cash','stock','reserve'])==current[:3] and
                        r.get('registration_date')==original[0]['registration_date'])
                    if r.get('cash_payment_date') in old_dates and proved_old_copy:
                        superseded.append(dict(instrument_id=code,ex_date=day,source_file_sha256=r['source_file_sha256'],
                            old_payment_date=r['cash_payment_date'],new_payment_date=original[0]['cash_payment_date'],
                            reason='vendor_row_keeps_explicitly_superseded_issuer_payment_date_original_preserved'))
                    else:retained.append(r)
            if original:
                values={comparable_cash_fields(r) for r in original}
                if len(values)!=1:status='CONFLICTING_PRIMARY_CASH_PLAN_FIELDS'
                else:
                    result=reconcile_distribution_observations(retained+original)
                    status=result['status']
                    if result['complete_dated_fields']:
                        selected=sorted(original,key=lambda r:r['article_code'])[0]
                        records.append(dict(result,instrument_id=code,source_pdf_sha256=selected['source_pdf_sha256'],
                            source_text_sha256=selected['source_text_sha256'],original_url=selected['document_url'],
                            source_articles=sorted(r['article_code'] for r in original),
                            primary_zero_stock_from_entire_cash_only_plan=True,full_physical_account_admission=False))
            decisions.append(dict(instrument_id=code,ex_date=day,status=status,original_documents=len(original),
                complete_dated_fields=bool(result and result['complete_dated_fields']),no_vendor_price_used_to_select_terms=True))
    pd.DataFrame(documents).to_csv(output/'document_reviews.csv',index=False)
    pd.DataFrame(decisions).to_csv(output/'event_decisions.csv',index=False)
    pd.DataFrame(superseded).to_csv(output/'explicit_correction_supersessions.csv',index=False)
    pd.DataFrame(records).to_json(output/'reviewed_actual_fields.jsonl',orient='records',lines=True,force_ascii=False)
    pd.DataFrame(records).to_csv(output/'reviewed_actual_fields.csv',index=False)
    write(output/'summary.json',dict(scope='isolated_ordinary_cash_fields_primary_plus_independent_vendor_corroboration',
        target_connections=len(targets),target_events=len(decisions),completed_event_fields=len(records),
        statuses=pd.Series([r['status'] for r in decisions],dtype=str).value_counts().to_dict(),
        full_physical_account_admission=False,original_prices_changed=0,stock_or_portfolio_returns_computed=0,
        factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in roots},authorization_sha256=digest(authorization),
        source_code_sha256=digest(Path(__file__)),parser_sha256=PARSER_SHA,reconciler_sha256=RECONCILER_SHA))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Primary ordinary cash fields',len(records),'/',len(decisions),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['base','observations','originals','authorization','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--original-supplement',type=Path,action='append',default=[]);p.add_argument('--text-variant',type=Path)
    a=p.parse_args();run(a.base,a.observations,a.originals,a.authorization,a.output,a.original_supplement,a.text_variant)
