"""Audit dated rights metadata and a quote reference, without holder returns."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_rights import rights_issue_source_evidence,rights_only_quoted_reference
from index_build.sources import digest

PARSER=Path(__import__('index_build.history_rights',fromlist=['x']).__file__)


def run(originals,inventory,fieldbook,authorization,output):
    if output.exists():raise ValueError('Use a fresh rights-only source packet')
    for root in [originals,inventory,fieldbook]:validate_files(root)
    cases=pd.read_csv(inventory/'connection_decisions.csv')
    cases=cases.loc[cases.event_type.eq('RIGHTS_ISSUE')]
    if cases.empty:raise ValueError('No typed rights events')
    notices=pd.read_csv(originals/'notices.csv');receipts=pd.read_csv(originals/'document_receipts.csv').set_index('article_code')
    market=pd.read_csv(fieldbook/'connection_decisions.csv',float_precision='round_trip').set_index(['instrument_id','trade_date'])
    authorized_quality_historical_rows('{"rows":[]}',['rows'],notices.notice_date.min(),notices.notice_date.max(),json.loads(authorization.read_text()))
    output.mkdir(parents=True);facts=[];decisions=[]
    (output/'source_code').mkdir()
    for path in [Path(__file__),PARSER]:(output/'source_code'/path.name).write_bytes(path.read_bytes())
    for case in cases.itertuples(index=False):
        selected=notices.loc[notices.instrument_id.eq(case.instrument_id)]
        result=[];offers=[]
        for n in selected.drop_duplicates('article_code').itertuples(index=False):
            kind='RESULT' if '配股发行结果公告' in n.title else 'OFFER' if '配股发行公告' in n.title else 'LISTING_PLAN' if '新增股份变动报告及上市公告书' in n.title else None
            if kind is None:continue
            meta=receipts.loc[n.article_code]
            if meta.status!='CAPTURED':continue
            pdf=originals/'pdf'/f'{n.article_code}.pdf';text=originals/'text'/f'{n.article_code}.txt'
            if digest(pdf)!=meta.document_sha256 or digest(text)!=meta.text_sha256:raise ValueError('Changed rights original')
            body=text.read_text()
            if not re.search(r'(?<!\d)'+case.instrument_id[3:]+r'(?!\d)',body.split('\f',1)[0]):raise ValueError('Wrong rights issuer')
            evidence=rights_issue_source_evidence(body)
            packet=dict(instrument_id=case.instrument_id,trade_date=case.trade_date,source_role=kind,article_code=n.article_code,
                notice_date=n.notice_date,original_url=meta.document_url,pdf_sha256=meta.document_sha256,text_sha256=meta.text_sha256,
                post_event_factual_followup=n.notice_date>case.trade_date,
                contemporaneous_receipt_proved=False,**evidence)
            facts.append(packet)
            if kind=='RESULT' and case.trade_date in evidence['ex_dates'] and n.notice_date<=case.trade_date:result.append(packet)
            if kind=='OFFER' and len(evidence['registration_dates'])==1 and n.notice_date<evidence['registration_dates'][0]:offers.append(packet)
        # No parameter is selected by agreement with the native quotation.
        terms={(p,q) for r in result for p in r['subscription_prices'] for q in r['actual_reference_ratios']}
        if len(result)!=1 or len(terms)!=1 or len(offers)!=1:raise ValueError('Ambiguous dated rights source roles')
        price,ratio=next(iter(terms));offer=offers[0]
        if offer['subscription_prices']!=[price] or len(offer['offered_holder_ratios'])!=1:raise ValueError('Offer/result mismatch')
        raw=market.loc[(case.instrument_id,case.trade_date)]
        expected=rights_only_quoted_reference(raw.previous_actual_close,price,ratio)
        tick=expected.quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
        native=Decimal(str(raw.quoted_pre_close))
        decisions.append(dict(instrument_id=case.instrument_id,trade_date=case.trade_date,event_type='RIGHTS_ISSUE',
            status='RIGHTS_ONLY_REFERENCE_FORMULA_MATCHES_NATIVE' if tick==native else 'RIGHTS_ONLY_REFERENCE_FORMULA_DIFFERS',
            source_result_article=result[0]['article_code'],source_offer_article=offer['article_code'],
            offered_holder_subscription_ratio=offer['offered_holder_ratios'][0],actual_issuer_reference_ratio=ratio,subscription_price=price,
            primary_expected_reference=str(tick),native_quoted_pre_close=str(native),
            source_parameter_selection_before_native_comparison=True,
            holder_subscription_not_inferred=True,cash_dividend_not_inferred=True,
            original_prices_changed=False,full_physical_account_admission=False))
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    write(output/'source_role_packets.json',facts)
    write(output/'summary.json',dict(scope='isolated_rights_issue_reference_and_dated_metadata_only',connections=len(d),
        statuses=d.status.value_counts().to_dict(),source_role_packets=len(facts),
        company_actual_reference_ratio_is_not_holder_subscription=True,
        expected_listing_is_not_actual_credit_or_listing_confirmation=True,
        physical_entitlements_certified=False,full_physical_account_admission=False,original_prices_changed=False,
        native_price_not_used_to_select_source_parameters=True,
        stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        authorization_sha256=digest(authorization),source_manifests={str(p):digest(p/'manifest.json') for p in [originals,inventory,fieldbook]},
        source_code_sha256=digest(Path(__file__)),parser_sha256=digest(PARSER),
        reference_formula_rule_url='https://www.szse.cn/www/investor/knowledge/t20181017_555756.html',
        issuer_result_explicitly_requires_actual_ratio_for_reference=True))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Rights-only reference and metadata',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['originals','inventory','fieldbook','authorization','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.originals,a.inventory,a.fieldbook,a.authorization,a.output)
