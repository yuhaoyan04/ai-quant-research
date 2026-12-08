"""Certify cash during a halt followed by explicitly non-adjusting reform."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_nonadjusting_reform import cash_then_nonadjusting_reform
from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.sources import digest


def run(candidate,inventory,originals,quotes,fieldbook,plan,output):
    if output.exists():raise ValueError('Use a fresh cash/reform source packet')
    for root in [inventory.parent,originals,quotes,fieldbook]:validate_files(root)
    config=json.loads(plan.read_text())
    if config['scope']!='cash_then_explicit_nonadjusting_reform_reference_only':raise ValueError('Wrong plan scope')
    sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=sha:raise ValueError('Different candidate history')
    keys=pd.read_csv(inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
    notices=pd.read_csv(originals/'notices.csv');receipts=pd.read_csv(originals/'document_receipts.csv').set_index('article_code')
    events=pd.read_json(fieldbook/'event_fields.jsonl',lines=True,convert_dates=False)
    output.mkdir(parents=True);repairs=[];reviews=[];evidence=[]
    for case in config['cases']:
        try:
            code,day=case['instrument_id'],case['trade_date'];target=keys.loc[(code,day)];docs=[]
            for role in ['cash','reform']:
                article=case[role+'_article'];n=notices.loc[notices.instrument_id.eq(code)&notices.article_code.eq(article)]
                if len(n)!=1:raise ValueError('No unique exact original identity')
                r=receipts.loc[article];original=originals/r.document_path;text=originals/'text'/(article+'.txt')
                if r.status!='CAPTURED' or digest(original)!=r.document_sha256 or digest(text)!=r.text_sha256:raise ValueError('Original document changed')
                docs.append(dict(article_code=article,notice_date=n.iloc[0].notice_date,title=n.iloc[0].title,body=text.read_text(),
                    document_url=r.document_url,document_sha256=digest(original),text_sha256=digest(text),document_format=r.document_format))
            cash,reform=docs;terms=cash_then_nonadjusting_reform(cash['body'],reform['body'],code)
            if (terms['nonadjusting_reform_resumption_date']!=day or not target.previous_actual_date<terms['cash_ex_date']<day or
                not cash['notice_date']<=terms['cash_registration_date'] or not reform['notice_date']<=day):
                raise ValueError('Cash and reform date roles are outside the actual quote window')
            known=events.loc[events.instrument_id.eq(code)&events.ex_date.gt(target.previous_actual_date)&events.ex_date.le(day)]
            if not set(known.ex_date)<={terms['cash_ex_date'],day}:raise ValueError('Another known action is not explained by these two originals')
            h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','trade_date','open','high','low','close','pre_close','pct_chg',
                'reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],filters=[('instrument_id','==',code),('trade_date','in',[pd.Timestamp(day),pd.Timestamp(target.previous_actual_date)])])
            h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index('trade_date');previous=h.loc[target.previous_actual_date];native=h.loc[day]
            if not native.observed_trade or not previous.observed_trade or native.qfq_status!='unconfirmed_action_break':raise ValueError('Wrong actual quote state')
            if previous.close!=target.previous_actual_close or native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg:raise ValueError('Original quote changed')
            reference=(Decimal(str(previous.close))-Decimal(terms['cash_per_original_share'])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
            if reference!=Decimal(str(native.pre_close)):raise ValueError('Declared cash and explicitly non-adjusting reform do not explain the quoted reference')
            proof=unchanged_bounded_quote_proof(quotes,code,target.previous_actual_date,day,previous,native,'sina')
            repairs.append(dict(security_id=native.security_id,instrument_id=code,trade_date=day,previous_close=previous.close,
                old_pre_close=native.pre_close,new_pre_close=native.pre_close,old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,
                kind='primary_document',proof_mode='dated_cash_then_explicit_nonadjusting_reform_and_independent_raw_quote',
                notice_date=reform['notice_date'],article_code=reform['article_code'],pdf_url=reform['document_url'],pdf_sha256=reform['document_sha256'],text_sha256=reform['text_sha256'],
                supplement_article=cash['article_code'],supplement_pdf_sha256=cash['document_sha256'],supplement_text_sha256=cash['text_sha256'],
                supplement_original_format=cash['document_format'],supplement_notice_date=cash['notice_date'],quote_sha256=proof['quote_sha256'],
                previous_actual_date=target.previous_actual_date,source_cash_ex_date=terms['cash_ex_date'],calendar_fieldbook_manifest_sha256=digest(fieldbook/'manifest.json'),
                explicit_nonadjusting_reform_verified=True,cash_and_reform_are_distinct_dated_events=True,no_adjustment_does_not_mean_zero_holder_shares=True,
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False))
            evidence.append(dict(instrument_id=code,trade_date=day,source_terms=terms,source_reference=str(reference),
                original_documents=[{k:v for k,v in d.items() if k!='body'} for d in docs],**proof))
            status,reason='DATED_CASH_AND_NONADJUSTING_REFORM_REFERENCE_CERTIFIED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='CASH_AND_NONADJUSTING_REFORM_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(**case,status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(reviews).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',certified=len(repairs),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,
        explicit_nonadjusting_reform_verified=True,cash_and_reform_are_distinct_dated_events=True,no_adjustment_does_not_mean_zero_holder_shares=True,
        candidate_history_sha256=sha,inventory_sha256=digest(inventory),quote_provider='sina',new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in [originals,quotes,fieldbook]},source_code_sha256=digest(Path(__file__))))
    (output/'source_code').mkdir()
    for path in [Path(__file__),plan,*[Path(__import__('index_build.'+m,fromlist=['x']).__file__) for m in ['history_nonadjusting_reform','history_cash_notices','history_quote_controls']]]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Cash then non-adjusting reform certificates',len(repairs),'/',len(config['cases']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','inventory','originals','quotes','fieldbook','plan','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.inventory,a.originals,a.quotes,a.fieldbook,a.plan,a.output)
