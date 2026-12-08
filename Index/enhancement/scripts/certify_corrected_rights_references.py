"""Certify retrospective rights references with an exact title-correction bridge."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_document_corrections import title_only_result_correction
from index_build.history_rights import historical_actual_rights_result, rights_only_quoted_reference
from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.sources import digest


def run(candidate, inventory, originals, quotes, plan, output):
    if output.exists():raise ValueError('Use a fresh corrected-rights reference packet')
    for p in [inventory.parent, originals, quotes]:validate_files(p)
    config=json.loads(plan.read_text())
    if config['scope']!='retrospective_title_corrected_rights_reference_only':raise ValueError('Wrong correction scope')
    history_sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=history_sha:
        raise ValueError('Inventory belongs to another history')
    keys=pd.read_csv(inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
    notices=pd.read_csv(originals/'notices.csv');receipts=pd.read_csv(originals/'document_receipts.csv').set_index('article_code')
    output.mkdir(parents=True);repairs=[];evidence=[];reviews=[]
    for case in config['cases']:
        try:
            instrument,day=case['instrument_id'],case['trade_date'];target=keys.loc[(instrument,day)]
            bodies={};metadata={}
            for role in ['original','updated','correction']:
                article=case[role+'_article'];ns=notices.loc[notices.instrument_id.eq(instrument)&notices.trade_date.eq(day)&notices.article_code.eq(article)]
                if len(ns)!=1:raise ValueError('Missing unique captured notice identity')
                receipt=receipts.loc[article];pdf=originals/'pdf'/(article+'.pdf');text=originals/'text'/(article+'.txt')
                if receipt.status!='CAPTURED' or digest(pdf)!=receipt.document_sha256 or digest(text)!=receipt.text_sha256:
                    raise ValueError('Original document or extraction changed')
                bodies[role]=text.read_text();metadata[role]=dict(article_code=article,notice_date=ns.iloc[0].notice_date,
                    source_title=ns.iloc[0].title,pdf_url=receipt.document_url,pdf_sha256=digest(pdf),text_sha256=digest(text))
            bridge=title_only_result_correction(bodies['original'],bodies['updated'],bodies['correction'],instrument)
            if (metadata['original']['notice_date']!=bridge['original_fact_publication_date'] or
                    metadata['updated']['notice_date']!=bridge['corrected_document_publication_date'] or
                    metadata['correction']['notice_date']!=bridge['corrected_document_publication_date']):
                raise ValueError('Captured publication metadata differs from explicit correction dates')
            terms=historical_actual_rights_result(bodies['updated'],bridge['original_fact_publication_date'])
            if terms['ex_date']!=day or not day<metadata['updated']['notice_date']<'2025-01-01':
                raise ValueError('Retrospective corrected document date must remain later than the event')
            h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','trade_date','open','high','low','close',
                'pre_close','pct_chg','reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],
                filters=[('instrument_id','==',instrument),('trade_date','in',[pd.Timestamp(target.previous_actual_date),pd.Timestamp(day)])])
            h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index('trade_date');previous=h.loc[target.previous_actual_date];native=h.loc[day]
            if native.qfq_status!='unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:
                raise ValueError('Not an unresolved reference between actual quotes')
            if previous.close!=target.previous_actual_close or native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg:
                raise ValueError('Original native quote changed')
            ratios={terms['actual_reference_ratio'],*terms['printed_reference_ratios']}
            ticks={rights_only_quoted_reference(previous.close,terms['subscription_price'],r).quantize(Decimal('.01'),rounding=ROUND_HALF_UP) for r in ratios}
            if len(ticks)!=1:raise ValueError('Exact issuance ratio and printed reference ratio imply different ticks')
            if ticks!={Decimal(str(native.pre_close))}:raise ValueError('All source-derived reference ticks differ from native quote')
            quote=unchanged_bounded_quote_proof(quotes,instrument,target.previous_actual_date,day,previous,native,'sina')
            updated=metadata['updated'];original=metadata['original'];memo=metadata['correction']
            repairs.append(dict(security_id=native.security_id,instrument_id=instrument,trade_date=day,
                previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,kind='primary_document',
                proof_mode='retrospective_corrected_rights_result_and_independent_raw_quote',**updated,
                original_article_code=original['article_code'],original_pdf_sha256=original['pdf_sha256'],
                correction_article_code=memo['article_code'],correction_pdf_sha256=memo['pdf_sha256'],
                quote_sha256=quote['quote_sha256'],original_fact_publication_date=bridge['original_fact_publication_date'],
                explicit_title_only_correction_verified=True,whole_remaining_body_identical=True,
                original_cancelled_version_not_controlling=True,actual_rights_reference_scope_verified=True,
                holder_subscription_not_inferred=True,cash_dividend_not_inferred=True,actual_holder_settlement_not_proved=True,
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,
                contemporaneous_download_receipt_proved=False,formal_trading_admission=False,
                validation_availability='retrospective_corrected_document_not_order_time_information'))
            evidence.append(dict(instrument_id=instrument,trade_date=day,document_bridge=bridge,documents=metadata,
                actual_rights_source_terms=terms,all_source_ratio_reference_ticks=sorted(map(str,ticks)),**quote))
            status,reason='RETROSPECTIVE_TITLE_CORRECTED_RIGHTS_REFERENCE_CERTIFIED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='CORRECTED_RIGHTS_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(**case,status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(reviews).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='retrospective_corrected_rights_reference_only',certified=len(repairs),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),original_prices_changed=False,
        physical_entitlements_certified=False,formal_trading_admission=False,contemporaneous_download_receipt_proved=False,
        explicit_title_only_correction_verified=True,whole_remaining_body_identical=True,
        original_cancelled_version_not_controlling=True,actual_rights_reference_scope_verified=True,
        candidate_history_sha256=history_sha,inventory_sha256=digest(inventory),quote_provider='sina',
        source_manifests={str(p):digest(p/'manifest.json') for p in [originals,quotes]},
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',source_code_sha256=digest(Path(__file__))))
    (output/'source_code').mkdir()
    for path in [Path(__file__),plan,*[Path(__import__('index_build.'+m,fromlist=['x']).__file__) for m in ['history_document_corrections','history_rights','history_quote_controls']]]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Corrected historical rights references',len(repairs),'/',len(config['cases']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','inventory','originals','quotes','plan','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.inventory,a.originals,a.quotes,a.plan,a.output)
