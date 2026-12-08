"""Verify exact issuer/supplement plans and declared virtual pricing terms."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import subprocess
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_cash_notices import distribution_calendar_evidence
from index_build.history_virtual_distribution import virtual_distribution_source_pair
from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.sources import digest


def run(candidate,inventory,originals,supplements,quotes,plan,output):
    if output.exists():raise ValueError('Use fresh virtual distribution certificates')
    for root in [inventory.parent,originals,supplements,quotes]:validate_files(root)
    config=json.loads(plan.read_text())
    if config['scope']!='source_bound_virtual_distribution_reference_only':raise ValueError('Wrong virtual pricing scope')
    sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=sha:raise ValueError('Candidate changed')
    keys=pd.read_csv(inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
    output.mkdir(parents=True);repairs=[];reviews=[];evidence=[]
    for case in config['cases']:
        try:
            code,day=case['instrument_id'],case['trade_date'];target=keys.loc[(code,day)]
            if not target.previous_actual_date<day<'2025-01-01':raise ValueError('Pre-2025 actual quote window required')
            docs=[]
            for role,root in [('issuer',originals),('supplement',supplements)]:
                article=case[role+'_article'];n=pd.read_csv(root/'notices.csv');n=n.loc[n.instrument_id.eq(code)&n.trade_date.eq(day)&n.article_code.eq(article)]
                if len(n)!=1:raise ValueError('Missing unique notice identity')
                receipt=pd.read_csv(root/'document_receipts.csv').set_index('article_code').loc[article]
                pdf=root/'pdf'/(article+'.pdf');text=root/'text'/(article+'.txt')
                if receipt.status!='CAPTURED' or digest(pdf)!=receipt.pdf_sha256:raise ValueError('Original PDF changed')
                docs.append(dict(article_code=article,body=text.read_text(),pdf_sha256=digest(pdf),text_sha256=digest(text),
                    notice_date=n.iloc[0].notice_date,title=n.iloc[0].title,pdf_url=receipt.pdf_url))
            issuer,support=docs
            if '实施公告' not in issuer['title'] or any(v in issuer['title'] for v in ['草案','预案','取消']):raise ValueError('Not an issuer implementation original')
            if '差异化分红' not in support['title'] or '法律意见书' not in support['title']:raise ValueError('Not the distribution legal supplement')
            calendar=distribution_calendar_evidence(issuer['body'])['fields'];calendar_extraction='layout'
            raw_sha=None
            if any(calendar[k] is None for k in ['ex_date','registration_date']):
                # -layout may interleave multi-line column headers. Read the
                # SAME immutable PDF in content-stream order, keep the derived
                # extraction, and reject any date conflict with the first text.
                (output/'calendar_extractions').mkdir(exist_ok=True)
                raw=output/'calendar_extractions'/(issuer['article_code']+'.raw.txt')
                subprocess.run(['pdftotext','-raw',str(originals/'pdf'/(issuer['article_code']+'.pdf')),str(raw)],check=True,capture_output=True)
                alternate=distribution_calendar_evidence(raw.read_text())['fields']
                if any(v is not None and alternate[k]!=v for k,v in calendar.items()):raise ValueError('Complete extraction dates conflict')
                calendar=alternate;calendar_extraction='same_original_pdf_content_stream_order';raw_sha=digest(raw)
            if calendar['ex_date']!=day or not calendar['registration_date'] or not all(d['notice_date']<=calendar['registration_date']<day for d in docs):
                raise ValueError('Source publication and actual ex-date roles differ')
            pair=virtual_distribution_source_pair(issuer['body'],support['body'],code,case['pricing_grammar'])
            h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','trade_date','open','high','low','close','pre_close','pct_chg',
                'reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],filters=[('instrument_id','==',code),
                    ('trade_date','in',[pd.Timestamp(day),pd.Timestamp(target.previous_actual_date)])])
            h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index('trade_date');previous=h.loc[target.previous_actual_date];native=h.loc[day]
            if not previous.observed_trade or not native.observed_trade or native.qfq_status!='unconfirmed_action_break':raise ValueError('Wrong actual quote states')
            if previous.close!=target.previous_actual_close or native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg:
                raise ValueError('Native quote changed')
            ticks={((Decimal(str(previous.close))-Decimal(v['cash']))/(1+Decimal(v['bonus']))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP) for v in pair['pricing_alternatives']}
            if len(ticks)!=1 or ticks!={Decimal(str(native.pre_close))}:raise ValueError('All declared virtual pricing alternatives must agree with the native tick')
            quote=unchanged_bounded_quote_proof(quotes,code,target.previous_actual_date,day,previous,native,'sina')
            repairs.append(dict(security_id=native.security_id,instrument_id=code,trade_date=day,previous_close=previous.close,
                old_pre_close=native.pre_close,new_pre_close=native.pre_close,old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,
                kind='primary_document',proof_mode='source_bound_virtual_distribution_formula_and_independent_raw_quote',
                **{k:issuer[k] for k in ['notice_date','article_code','pdf_url','pdf_sha256','text_sha256']},
                supplement_article=support['article_code'],supplement_pdf_sha256=support['pdf_sha256'],supplement_text_sha256=support['text_sha256'],
                supplement_notice_date=support['notice_date'],quote_sha256=quote['quote_sha256'],
                exact_legal_identity_and_plan_bridge_verified=True,all_pricing_terms_source_bound=True,
                declared_virtual_pricing_distinct_from_holder_terms=True,professional_application_is_not_exchange_approval=True,
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False))
            evidence.append(dict(instrument_id=code,trade_date=day,source_pair=pair,calendar=calendar,
                calendar_extraction=calendar_extraction,calendar_extraction_sha256=raw_sha,reference_ticks=sorted(map(str,ticks)),**quote))
            status,reason='EXACT_SOURCE_PLAN_VIRTUAL_PRICING_REFERENCE_CERTIFIED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='VIRTUAL_DISTRIBUTION_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(**case,status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(reviews).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',certified=len(repairs),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),original_prices_changed=False,physical_entitlements_certified=False,
        formal_trading_admission=False,exact_legal_identity_and_plan_bridge_verified=True,all_pricing_terms_source_bound=True,
        declared_virtual_pricing_distinct_from_holder_terms=True,professional_application_is_not_exchange_approval=True,
        candidate_history_sha256=sha,inventory_sha256=digest(inventory),quote_provider='sina',new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in [originals,supplements,quotes]},source_code_sha256=digest(Path(__file__))))
    (output/'source_code').mkdir()
    for path in [Path(__file__),plan,*[Path(__import__('index_build.'+m,fromlist=['x']).__file__) for m in ['history_virtual_distribution','history_cash_notices','history_quote_controls']]]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Source-bound virtual distributions',len(repairs),'/',len(config['cases']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['candidate','inventory','originals','supplements','quotes','plan','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.inventory,a.originals,a.supplements,a.quotes,a.plan,a.output)
