"""Certify quoted references from complete source-scoped holder plans only."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import subprocess

import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_cash_notices import distribution_calendar_evidence
from index_build.history_holder_plans import historical_holder_plan, normalized, sequential_cash_calendar
from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.history_rights import historical_actual_rights_result, rights_only_quoted_reference
from index_build.sources import digest
from index_build.announcement_text import notice_lifecycle
from index_build.pdf_security_identity import labelled_security_code


def run(candidate, inventory, originals, quotes, plan, output,quote_provider='sohu',fieldbook=None):
    if output.exists():raise ValueError('Use a fresh scoped plan reference packet')
    for p in [inventory.parent,originals,quotes]:validate_files(p)
    config=json.loads(plan.read_text())
    if config['scope']!='complete_historical_holder_scheme_reference_only':raise ValueError('Plan scope changed')
    sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=sha:
        raise ValueError('Unknown inventory belongs to another candidate')
    keys=pd.read_csv(inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
    events=None
    if fieldbook:
        if any(c['scheme_grammar']=='actual_rights_result' for c in config['cases']):raise ValueError('Actual rights results require their separate date protocol')
        validate_files(fieldbook);events=pd.read_json(fieldbook/'event_fields.jsonl',lines=True,convert_dates=False)
        original_keys=pd.read_csv(fieldbook/'connection_decisions.csv',float_precision='round_trip').set_index(['instrument_id','trade_date'])
        for c in config['cases']:
            key=(c['instrument_id'],c['trade_date'])
            if any(keys.loc[key,k]!=original_keys.loc[key,k] for k in ['previous_actual_date','previous_actual_close']):
                raise ValueError('Company-event fieldbook has another actual predecessor')
    notices=pd.read_csv(originals/'notices.csv');receipts=pd.read_csv(originals/'document_receipts.csv').set_index('article_code')
    dates=set();codes=set()
    for c in config['cases']:
        row=keys.loc[(c['instrument_id'],c['trade_date'])]
        if not row.previous_actual_date<c['trade_date']<'2025-01-01':raise ValueError('Pre-2025 actual quote interval required')
        dates.update([row.previous_actual_date,c['trade_date']]);codes.add(c['instrument_id'])
    h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','open','high','low','close',
        'pre_close','pct_chg','reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],
        filters=[('instrument_id','in',sorted(codes)),('trade_date','in',[pd.Timestamp(v) for v in dates])])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    output.mkdir(parents=True);repairs=[];reviews=[];evidence=[]
    for c in config['cases']:
        try:
            key=(c['instrument_id'],c['trade_date']);target=keys.loc[key];native=h.loc[key]
            previous=h.loc[(c['instrument_id'],target.previous_actual_date)]
            if native.qfq_status!='unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:
                raise ValueError('Only unknown references between actual quotes may be certified')
            if native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg or previous.close!=target.previous_actual_close:
                raise ValueError('Original native quotation changed')
            article=c['issuer_article'];ns=notices.loc[notices.instrument_id.eq(c['instrument_id'])&notices.trade_date.eq(c['trade_date'])&notices.article_code.eq(article)]
            rights=c['scheme_grammar']=='actual_rights_result'
            title_role='发行结果公告' if rights else '实施公告'
            if len(ns)!=1 or ns.iloc[0].notice_date>c['trade_date']:
                raise ValueError('Not a dated current issuer implementation original')
            title=ns.iloc[0].title
            alternative_cash_title=(c['scheme_grammar']=='two_leg_aggregate_cash_only' and '派发' in title and '股息公告' in title)
            if title_role not in title and not alternative_cash_title:raise ValueError('Not an actual distribution/result announcement title')
            if notice_lifecycle(ns.iloc[0].title)=='CANCELLED':raise ValueError('A cancelled issuer version is not a current implementation original')
            receipt=receipts.loc[article];pdf=originals/'pdf'/(article+'.pdf');text=originals/'text'/(article+'.txt')
            if receipt.status!='CAPTURED' or digest(pdf)!=receipt.pdf_sha256:raise ValueError('Original issuer PDF changed')
            body=text.read_text()
            geometry=None
            if not re.search(r'(?<!\d)'+c['instrument_id'][3:]+r'(?!\d)',normalized(body.split('\f',1)[0])):
                # Fake-bold PDF layers can concatenate 600741 twice. Derive a
                # literal labelled code word from page geometry, never dedup digits.
                (output/'identity_geometry').mkdir(exist_ok=True)
                bbox=output/'identity_geometry'/(article+'.html')
                subprocess.run(['pdftotext','-f','1','-l','1','-bbox',str(pdf),str(bbox)],check=True,capture_output=True)
                if labelled_security_code(bbox.read_bytes())!=c['instrument_id'][3:]:raise ValueError('PDF security-code word differs')
                geometry=digest(bbox)
            sequential=c['scheme_grammar']=='cash_after_separately_dated_capital_increase'
            calendar=sequential_cash_calendar(body) if sequential else distribution_calendar_evidence(body)
            fields=calendar['fields']
            if rights:
                terms=historical_actual_rights_result(body,ns.iloc[0].notice_date)
                if terms['ex_date']!=c['trade_date']:raise ValueError('Actual rights ex-date differs')
                reference=rights_only_quoted_reference(previous.close,terms['subscription_price'],terms['actual_reference_ratio']).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
                holder_scope=terms['share_basis'];mode='actual_dated_issuer_rights_result_and_independent_raw_quote'
            else:
                dated=(target.previous_actual_date<fields['ex_date']<=c['trade_date']) if fieldbook and fields['ex_date'] else fields['ex_date']==c['trade_date']
                if not dated or not fields['registration_date'] or not ns.iloc[0].notice_date<=fields['registration_date']<fields['ex_date']:
                    raise ValueError('Source-declared registration/ex-date roles do not establish this event')
                if fieldbook:
                    current=events.loc[events.instrument_id.eq(c['instrument_id'])&events.ex_date.gt(target.previous_actual_date)&events.ex_date.le(c['trade_date'])]
                    if set(current.ex_date)!={fields['ex_date']}:raise ValueError('The window contains another or missing known company event')
                terms=historical_holder_plan(body,c['scheme_grammar'])
                reference=((Decimal(str(previous.close))-terms['cash'])/(1+terms['stock']+terms['reserve'])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
                if sequential:
                    if not calendar['earlier_capital_ex_date']<=target.previous_actual_date:
                        raise ValueError('Earlier capital stage has not passed before actual predecessor quote')
                    exact=(Decimal(str(previous.close))-terms['exact_cash']).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
                    if exact!=reference:raise ValueError('Exact cash total and displayed per-ten cash imply different price ticks')
                holder_scope=terms['scope'];mode='complete_scoped_holder_plan_in_event_window_and_independent_raw_quote' if fieldbook else 'complete_scoped_holder_plan_and_independent_raw_quote'
            # Source roles and all parameters are determined before comparison.
            if reference!=Decimal(str(native.pre_close)):raise ValueError('Full source scheme differs from native reference tick')
            proof=unchanged_bounded_quote_proof(quotes,c['instrument_id'],target.previous_actual_date,c['trade_date'],previous,native,quote_provider)
            repairs.append(dict(security_id=native.security_id,instrument_id=c['instrument_id'],trade_date=c['trade_date'],
                previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,kind='primary_document',
                proof_mode=mode,notice_date=ns.iloc[0].notice_date,
                article_code=article,pdf_url=receipt.pdf_url,pdf_sha256=receipt.pdf_sha256,text_sha256=digest(text),quote_sha256=proof['quote_sha256'],
                all_plan_parameters_explicit=True,zero_legs_from_complete_scheme=not rights,source_holder_scope=holder_scope,
                actual_rights_reference_scope_verified=rights,holder_subscription_not_inferred=True,cash_dividend_not_inferred=rights,
                source_event_window_verified=fieldbook is not None,previous_actual_date=target.previous_actual_date,
                source_action_window_dates=fields['ex_date'] if fieldbook else None,
                calendar_fieldbook_manifest_sha256=digest(fieldbook/'manifest.json') if fieldbook else None,
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,
                contemporaneous_download_receipt_proved=False,actual_holder_settlement_not_proved=True))
            private_terms={k:str(v) for k,v in terms.items()}
            evidence.append(dict(instrument_id=c['instrument_id'],trade_date=c['trade_date'],source_terms=private_terms,
                source_calendar=calendar,source_reference_tick=str(reference),physical_holder_account_not_certified=True,
                security_code_geometry_verified=geometry is not None,security_code_bbox_sha256=geometry,**proof))
            status,reason='COMPLETE_SCOPED_PLAN_AND_INDEPENDENT_QUOTE_CERTIFIED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='SCOPED_HOLDER_PLAN_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(**c,status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(reviews).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',certified=len(repairs),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),original_prices_changed=False,physical_entitlements_certified=False,
        formal_trading_admission=False,all_plan_parameters_explicit=True,
        zero_legs_from_complete_scheme=all(c['scheme_grammar']!='actual_rights_result' for c in config['cases']),
        actual_rights_reference_scope_verified=all(c['scheme_grammar']=='actual_rights_result' for c in config['cases']),
        source_event_window_verified=fieldbook is not None,calendar_fieldbook_manifest_sha256=digest(fieldbook/'manifest.json') if fieldbook else None,
        candidate_history_sha256=sha,inventory_sha256=digest(inventory),source_plan_sha256=digest(plan),quote_provider=quote_provider,
        source_manifests={str(p):digest(p/'manifest.json') for p in [originals,quotes,*([fieldbook] if fieldbook else [])]},new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_code_sha256=digest(Path(__file__))))
    (output/'source_code').mkdir()
    for p in [plan,Path(__file__),Path(__import__('index_build.history_holder_plans',fromlist=['x']).__file__),
              Path(__import__('index_build.history_cash_notices',fromlist=['x']).__file__),Path(__import__('index_build.history_quote_controls',fromlist=['x']).__file__),
              Path(__import__('index_build.history_rights',fromlist=['x']).__file__),Path(__import__('index_build.pdf_security_identity',fromlist=['x']).__file__)]:
        (output/'source_code'/p.name).write_bytes(p.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Complete scoped holder plan quote certificates',len(repairs),'/',len(config['cases']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','inventory','originals','quotes','plan','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--quote-provider',choices=['sohu','eastmoney','sina'],default='sohu')
    p.add_argument('--fieldbook',type=Path)
    a=p.parse_args();run(a.candidate,a.inventory,a.originals,a.quotes,a.plan,a.output,a.quote_provider,a.fieldbook)
