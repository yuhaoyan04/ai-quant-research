"""Audit actual-holder share ratios without fitting provider reference prices.

This is a field-level evidence ledger. Unproved cash, receipt and allocation
terms remain open; company total capital never substitutes for owned shares.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata
import pandas as pd
from index_build.history_entitlements import floating_reform_share_terms,original_holder_stock_exclusions,shareholder_total_return,current_reform_summary
from index_build.history_action_terms import implementation_dates
from index_build.sources import digest
from collect_full_history_evidence import write,SOURCE
from audit_full_history import validate_files

PARSER_SHA_AT_IMPORT=digest(Path(__import__('index_build.history_entitlements',fromlist=['x']).__file__))


def run(candidate,remaining,cninfo,external,texts,output):
    if output.exists():raise ValueError('Use fresh actual-holder evidence output')
    for root in [remaining,cninfo,external,texts]:validate_files(root)
    output.mkdir(parents=True)
    sys.path.insert(0,str(SOURCE.parents[2]/'src'))
    from quant_research.differential_actions import ex_dates
    source_modules=[Path(__file__),Path(__import__('index_build.history_entitlements',fromlist=['x']).__file__),
        Path(__import__('index_build.history_action_terms',fromlist=['x']).__file__),
        Path(__import__('quant_research.differential_actions',fromlist=['x']).__file__)]
    (output/'source_code').mkdir()
    for path in source_modules:(output/'source_code'/path.name).write_bytes(path.read_bytes())
    u=pd.read_csv(remaining/'remaining_unproved_connections.csv',float_precision='round_trip')
    h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','close','observed_trade']);h=h.loc[h.observed_trade].sort_values(['security_id','trade_date'])
    h['previous_close']=h.groupby('security_id').close.shift();h['previous_date']=h.groupby('security_id').trade_date.shift();h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h.previous_date=h.previous_date.dt.strftime('%Y-%m-%d')
    u=u.drop(columns=['close']).merge(h,on=['security_id','instrument_id','trade_date'],validate='one_to_one');all_notices=[];documents={}
    for root in [cninfo,external]:
        d=pd.read_csv(root/'document_receipts.csv').set_index('article_code');n=pd.read_csv(root/'notices.csv')
        for r in n.drop_duplicates('article_code').itertuples(index=False):
            if r.article_code not in d.index or d.loc[r.article_code,'status']!='CAPTURED':continue
            textpath=(texts if root==external else root/'text')/f'{r.article_code}.txt';meta=d.loc[r.article_code]
            documents[r.article_code]=(textpath.read_text(),digest(textpath),meta.pdf_sha256,meta.pdf_url)
        all_notices.append(n)
    n=pd.concat(all_notices,ignore_index=True);rows=[];decisions=[]
    for r in u.itertuples(index=False):
        candidates=[]
        for notice in n.loc[n.instrument_id.eq(r.instrument_id)&n.trade_date.eq(r.trade_date)].itertuples(index=False):
            if notice.article_code not in documents or notice.notice_date>r.trade_date:continue
            if not any(v in notice.title for v in ['实施','除权','恢复上市','出资人','重整']):continue
            if any(v in notice.title for v in ['说明书','意见','草案','预案']):continue
            text,textsha,pdfsha,url=documents[notice.article_code]
            if not re.search(r'(?<!\d)'+r.instrument_id[3:]+r'(?!\d)',unicodedata.normalize('NFKC',text)[:1800]):continue
            dates=sorted(day for day in ex_dates(text)|implementation_dates(text) if r.previous_date<day<=r.trade_date)
            if not dates:continue
            terms=floating_reform_share_terms(text);exclusions=original_holder_stock_exclusions(text);summary=current_reform_summary(text)
            if not terms['terms'] and not exclusions:continue
            record=dict(instrument_id=r.instrument_id,trade_date=r.trade_date,previous_date=r.previous_date,
                previous_close=r.previous_close,close=r.close,provider_reference=r.pre_close,
                effective_dates=','.join(dates),article_code=notice.article_code,notice_date=notice.notice_date,
                pdf_url=url,pdf_sha256=pdfsha,text_sha256=textsha,
                actual_floating_bonus=summary['actual_bonus'] if summary else terms['unambiguous_bonus'],share_ratio_ambiguous=False if summary else terms['ambiguity'],
                whole_document_unambiguous_bonus=terms['unambiguous_bonus'],whole_document_share_ratio_ambiguous=terms['ambiguity'],
                current_plan_summary_json=json.dumps(summary,ensure_ascii=False),
                literal_share_terms_json=json.dumps(terms['terms'],ensure_ascii=False),
                original_holder_stock_exclusions_json=json.dumps(exclusions,ensure_ascii=False),
                actual_holder_cash_verified=False,cash_receipt_date_verified=False,share_delivery_date_verified=False,
                contemporaneous_download_receipt_proved=False,may_use_as_order_time_evidence=False,
                company_total_capital_is_not_holder_entitlement=True,
                full_physical_account_admission=False)
            candidates.append(record);rows.append(record)
        ratios={round(c['actual_floating_bonus'],12) for c in candidates if c['actual_floating_bonus'] is not None}
        excluded=any(json.loads(c['original_holder_stock_exclusions_json']) for c in candidates)
        decision='UNAMBIGUOUS_FLOATING_SHARE_RATIO' if len(ratios)==1 and not excluded else 'EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION' if excluded and not ratios else 'CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS'
        decisions.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,status=decision,
            unambiguous_actual_bonus=next(iter(ratios)) if len(ratios)==1 and not excluded else 0. if excluded and not ratios else None,
            documents=len(candidates),cash_and_delivery_terms_still_required=True))
    pd.DataFrame(rows).to_parquet(output/'literal_actual_holder_terms.parquet',index=False);pd.DataFrame(rows).to_csv(output/'literal_actual_holder_terms.csv',index=False)
    d=pd.DataFrame(decisions);d.to_csv(output/'event_decisions.csv',index=False)
    write(output/'summary.json',dict(events=len(u),decisions=d.status.value_counts().to_dict(),
        automatic_reference_overrides=0,physical_account_admission=False,new_fits=0,new_backtests=0,
        source_manifests={str(root):digest(root/'manifest.json') for root in [candidate,remaining,cninfo,external,texts]},
        source_code_snapshots_retained=True,
        source_code_sha256=digest(Path(__file__)),parser_sha256=PARSER_SHA_AT_IMPORT))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Actual-holder share evidence',d.status.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['candidate','remaining','cninfo','external','texts','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.remaining,a.cninfo,a.external,a.texts,a.output)
