"""Check issuer pricing clauses without fitting entitlements to market gaps."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import sys
import pandas as pd
from collect_full_history_evidence import write
from index_paths import WORKSPACE
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_pricing_clauses import published_reference_clauses
from index_build.history_cash_notices import distribution_calendar_evidence
from index_build.sources import digest
from audit_full_history import validate_files

PARSER_FILE=Path(__import__('index_build.history_pricing_clauses',fromlist=['x']).__file__)
DATE_PARSER_FILE=Path(__import__('index_build.history_cash_notices',fromlist=['x']).__file__)
TEXT_PARSER_FILE=Path(__import__('index_build.announcement_text',fromlist=['x']).__file__)
PARSER_SHA=digest(PARSER_FILE);DATE_PARSER_SHA=digest(DATE_PARSER_FILE);TEXT_PARSER_SHA=digest(TEXT_PARSER_FILE)


def implementation_title(title):
    old=any(t in title for t in ['权益分派实施','权益分配实施','分红派息实施','利润分配实施'])
    expanded='实施公告' in title and any(t in title for t in ['利润分配','分红派息','资本公积金转增'])
    corrected='更正' in title and any(t in title for t in ['权益分派','利润分配'])
    return (old or expanded or corrected) and not any(t in title for t in ['法律意见','核查意见','专项意见','预案','草案'])


def run(reconciled,authorization,output,supplements=(),crosswalk=None,text_variants=()):
    if output.exists():raise ValueError('Use a fresh issuer-reference audit')
    f=pd.read_csv(reconciled/'connection_decisions.csv',float_precision='round_trip')
    a=json.loads(authorization.read_text());authorized_quality_historical_rows('{"rows":[]}',['rows'],f.trade_date.min(),f.trade_date.max(),a)
    sys.path.insert(0,str(WORKSPACE/'A-Share/src'))
    from quant_research.differential_actions import ex_dates
    source=WORKSPACE/'A-Share/data/processed/a_share_final_holdout_v66/sources/actual_notices'
    supplemental=[];old={};variants={}
    for root in text_variants:
        validate_files(root)
        for v in pd.read_csv(root/'document_receipts.csv').itertuples(index=False):
            if v.status!='CAPTURED':continue
            text=root/'text'/f'{v.article_code}.txt'
            if digest(text)!=v.text_sha256:raise ValueError('Changed alternate extraction')
            variants.setdefault((v.article_code,v.document_sha256),[]).append((text.read_text(),v.text_sha256,v.extraction_mode))
    if crosswalk:
        pairs=pd.read_csv(crosswalk,dtype=str);old=dict(zip(pairs.new_code,pairs.old_code))
    for root in supplements:
        validate_files(root)
        supplemental.append((root,pd.read_csv(root/'notices.csv'),pd.read_csv(root/'document_receipts.csv').set_index('article_code')))
    output.mkdir(parents=True);decisions=[];clauses=[];receipts=[];cache={};admission_reviews=[]
    (output/'source_code').mkdir()
    for path in [Path(__file__),PARSER_FILE,DATE_PARSER_FILE,TEXT_PARSER_FILE]:(output/'source_code'/path.name).write_bytes(path.read_bytes())
    targets=f.loc[f.status.eq('CROSS_CHECKED_ACTUAL_TERMS_QUOTED_REFERENCE_DIFFERS')]
    for row in targets.itertuples(index=False):
        code=row.instrument_id[3:];query=source/'queries'/f'{code}_{row.trade_date}.json'
        eligible=[];query_sha=None;status='NO_LOCAL_IMPLEMENTATION_ORIGINAL'
        def admit_one(body,pdf_sha,text_sha,article,notice_date,extraction_mode):
            identity=any(re.search(r'(?<!\d)'+c+r'(?!\d)',body.split('\f',1)[0]) for c in {code,old.get(code,code)})
            calendar=distribution_calendar_evidence(body)
            if calendar['source_date_candidates']['ex_date']:
                dates={calendar['fields']['ex_date']} if calendar['fields']['ex_date'] else set()
            else:dates=ex_dates(body)
            dated=row.trade_date in dates;parsed=published_reference_clauses(body) if identity and dated else []
            admission_reviews.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,article_code=article,
                source_issuer_code_verified=identity,source_ex_date_matched=dated,complete_equation_count=len(parsed),
                source_ex_date_candidates=';'.join(calendar['source_date_candidates']['ex_date']),
                source_ex_dates_outside_current_registration_payment_interval=';'.join(calendar['ex_dates_outside_current_registration_payment_interval']),
                derived_date_footer_recovery_applied=calendar['derived_date_footer_recovery_applied'],
                explicit_replacement_scope_applied=calendar['explicit_replacement_implementation_scope_applied'],
                superseded_preface_date_candidates_json=json.dumps(calendar['superseded_preface_date_candidates'],sort_keys=True),
                extraction_mode=extraction_mode,
                original_pdf_sha256=pdf_sha,text_sha256=text_sha,native_price_not_used_to_select_equations=True))
            for clause in parsed:
                entry=dict(instrument_id=row.instrument_id,trade_date=row.trade_date,article_code=article,notice_date=notice_date,
                    document_url=f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf',pdf_sha256=pdf_sha,text_sha256=text_sha,extraction_mode=extraction_mode,**clause)
                eligible.append(entry);clauses.append(entry)
        def admit_body(body,pdf_sha,text_sha,article,notice_date):
            admit_one(body,pdf_sha,text_sha,article,notice_date,'archived_text')
            for alternate,alternate_sha,mode in variants.get((article,pdf_sha),[]):
                if alternate_sha==text_sha:continue
                admit_one(alternate,pdf_sha,alternate_sha,article,notice_date,mode)
        if query.is_file():
            q=json.loads(query.read_text());query_sha=digest(query)
            if q.get('code')!=code or q.get('trade_date')!=row.trade_date:raise ValueError('Historical source query identity mismatch')
            for n in q['notices']:
                if n['notice_date']>row.trade_date:continue
                article=n['article_code'];pdf=source/'pdf'/f'{article}.pdf';meta=pdf.with_suffix('.json');text=source/'text'/f'{article}.txt'
                if not (meta.exists() and pdf.exists() and text.exists()):continue
                if article not in cache:
                    m=json.loads(meta.read_text());body=text.read_text();pdf_sha=digest(pdf);text_sha=digest(text)
                    if not m.get('ok'):continue
                    expected=m.get('sha256') or m.get('pdf_sha256')
                    if expected and expected!=pdf_sha:raise ValueError('Archived original PDF changed')
                    if m.get('text_sha256') and m['text_sha256']!=text_sha:raise ValueError('Archived original text changed')
                    cache[article]=(body,pdf_sha,text_sha)
                    receipts.append(dict(article_code=article,original_pdf_path=str(pdf),pdf_sha256=pdf_sha,text_path=str(text),text_sha256=text_sha,source_receipt_sha256=digest(meta)))
                body,pdf_sha,text_sha=cache[article]
                admit_body(body,pdf_sha,text_sha,article,n['notice_date'])
            status='NO_UNAMBIGUOUS_COMPLETE_PRICING_EQUATION'
        for root,notices,documents in supplemental:
            selected=notices.loc[notices.instrument_id.eq(row.instrument_id)&notices.notice_date.le(row.trade_date)]
            for n in selected.drop_duplicates('article_code').itertuples(index=False):
                title=n.title
                if not implementation_title(title):continue
                receipt=documents.loc[n.article_code]
                if receipt.status!='CAPTURED':continue
                pdf=root/'pdf'/f'{n.article_code}.pdf';text=root/'text'/f'{n.article_code}.txt';key=str(pdf)
                if key not in cache:
                    pdf_sha=digest(pdf);text_sha=digest(text)
                    if pdf_sha!=receipt.document_sha256 or text_sha!=receipt.text_sha256:raise ValueError('Changed supplemental issuer original')
                    cache[key]=(text.read_text(),pdf_sha,text_sha)
                    receipts.append(dict(article_code=n.article_code,original_pdf_path=str(pdf),pdf_sha256=pdf_sha,text_path=str(text),text_sha256=text_sha,source_receipt_sha256=digest(root/'document_receipts.csv')))
                admit_body(*cache[key],n.article_code,n.notice_date)
                status='NO_UNAMBIGUOUS_COMPLETE_PRICING_EQUATION'
        expected=None;difference=None
        if eligible:
            terms={(Decimal(r['cash_exact_decimal']),Decimal(r['bonus_exact_decimal'])) for r in eligible}
            if len(terms)!=1:status='CONFLICTING_ISSUER_PRICING_CLAUSES_REQUIRE_REVIEW'
            else:
                cash,bonus=next(iter(terms));expected=float((Decimal(str(row.previous_actual_close))-cash)/(1+bonus));difference=row.quoted_pre_close-expected
                status='PRIMARY_PRICING_CLAUSE_EXPLAINS_REFERENCE' if abs(difference)<=.010001+2e-6*abs(row.previous_actual_close) else 'PRIMARY_CLAUSE_DIFFERS_FROM_QUOTED_REFERENCE'
        decisions.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,status=status,primary_clause_count=len(eligible),
            primary_expected_reference=expected,reference_difference=difference,source_query_sha256=query_sha,
            quoted_reference_terms_are_not_actual_holder_distribution=True,physical_entitlement_admission=False,reference_override_admitted=False))
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    pd.DataFrame(clauses).to_csv(output/'primary_clauses.csv',index=False);pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    pd.DataFrame(admission_reviews).to_csv(output/'source_admission_reviews.csv',index=False)
    write(output/'summary.json',dict(target_connections=len(d),statuses=d.status.value_counts().to_dict(),original_documents=len(receipts),
        primary_clauses=len(clauses),physical_entitlements_not_inferred_from_reference=True,stock_or_portfolio_returns_computed=0,
        factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_reconciled_manifest_sha256=digest(reconciled/'manifest.json'),authorization_sha256=digest(authorization),
        supplemental_source_manifests={str(p):digest(p/'manifest.json') for p in supplements},
        alternate_text_source_manifests={str(p):digest(p/'manifest.json') for p in text_variants},
        all_complete_extractions_must_agree_before_native_comparison=True,
        source_code_sha256=digest(Path(__file__)),parser_sha256=PARSER_SHA,date_parser_sha256=DATE_PARSER_SHA,date_footer_parser_sha256=TEXT_PARSER_SHA,
        numeric_formula_parameters_kept_as_exact_decimals=True,conflicts_not_merged_by_fixed_decimal_rounding=True))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Primary pricing clause audit',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['reconciled','authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--original-source',type=Path,action='append',default=[]);p.add_argument('--crosswalk',type=Path)
    p.add_argument('--text-variant',type=Path,action='append',default=[])
    a=p.parse_args();run(a.reconciled,a.authorization,a.output,a.original_source,a.crosswalk,a.text_variant)
