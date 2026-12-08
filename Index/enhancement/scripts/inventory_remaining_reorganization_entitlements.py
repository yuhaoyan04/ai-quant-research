"""Inventory literal original-holder clauses in unresolved reorganizations."""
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
from index_build.history_entitlements import original_holder_stock_exclusions
from index_build.sources import digest


def run(fieldbook,originals,output):
    if output.exists():raise ValueError('Use fresh original-holder clause inventory')
    validate_files(fieldbook);validate_files(originals)
    events=pd.read_csv(fieldbook/'event_fields.csv');connections=pd.read_csv(fieldbook/'connection_decisions.csv')
    nonordinary=events.loc[events.status.eq('NONORDINARY_HOLDER_ALLOCATION_REQUIRES_REVIEW')]
    nonordinary_keys=pd.MultiIndex.from_frame(nonordinary[['instrument_id','ex_date']].rename(columns={'ex_date':'trade_date'}))
    targets=connections.loc[connections.status.eq('NO_ACTION_RECORD_NOT_ZERO_PROOF')|
        pd.MultiIndex.from_frame(connections[['instrument_id','trade_date']]).isin(nonordinary_keys)]
    notices=pd.read_csv(originals/'notices.csv');receipts=pd.read_csv(originals/'document_receipts.csv').set_index('article_code')
    sys.path.insert(0,str(WORKSPACE/'A-Share/src'));from quant_research.differential_actions import ex_dates
    output.mkdir(parents=True);rows=[];decisions=[]
    for r in targets.itertuples(index=False):
        start=(pd.Timestamp(r.trade_date)-pd.Timedelta(days=50)).strftime('%Y-%m-%d')
        selected=notices.loc[notices.instrument_id.eq(r.instrument_id)&notices.notice_date.between(start,r.trade_date)]
        eligible=[]
        for n in selected.drop_duplicates('article_code').itertuples(index=False):
            if not any(k in n.title for k in ['转增','出资人','除权','复牌','重整计划执行']):continue
            if any(k in n.title for k in ['法律意见','回复','专项','草案','股票交易异常']):continue
            receipt=receipts.loc[n.article_code]
            if receipt.status!='CAPTURED':continue
            pdf=originals/'pdf'/f'{n.article_code}.pdf';text=originals/'text'/f'{n.article_code}.txt'
            if digest(pdf)!=receipt.document_sha256 or digest(text)!=receipt.text_sha256:raise ValueError('Changed issuer original')
            body=text.read_text();s=re.sub(r'\s+','',unicodedata.normalize('NFKC',body))
            identity=bool(re.search(r'(?<!\d)'+r.instrument_id[3:]+r'(?!\d)',body.split('\f',1)[0]))
            dates=ex_dates(body)|implementation_dates(body);dated=r.trade_date in dates
            clauses=[c for c in re.split('[。；]',s) if any(k in c for k in ['原股东','原有股东','全体股东','每10股','原流通股'])]
            record=dict(instrument_id=r.instrument_id,trade_date=r.trade_date,article_code=n.article_code,notice_date=n.notice_date,title=n.title,
                original_url=receipt.document_url,pdf_sha256=receipt.document_sha256,text_sha256=receipt.text_sha256,
                original_issuer_code_verified=identity,target_date_declared=dated,source_effective_dates=';'.join(sorted(dates)),
                literal_holder_clauses_json=json.dumps(clauses,ensure_ascii=False),
                explicit_original_holder_share_exclusions_json=json.dumps(original_holder_stock_exclusions(body),ensure_ascii=False),
                zero_cash_not_inferred_from_missing_calendar=True,company_capital_not_used_as_holder_shares=True,automatic_entitlement_admission=False)
            rows.append(record)
            if dated and identity:eligible.append(record)
        decisions.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,dated_issuer_originals=len(eligible),
            status='DATED_PRIMARY_HOLDER_CLAUSES_REQUIRE_SCOPE_AND_CASH_REVIEW' if eligible else 'NO_DATED_VERIFIED_IMPLEMENTATION_ORIGINAL',
            automatic_entitlement_admission=False,full_physical_account_admission=False))
    pd.DataFrame(rows).to_csv(output/'original_holder_clause_inventory.csv',index=False)
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    write(output/'summary.json',dict(scope='isolated_reorganization_original_holder_clause_inventory_only',connections=len(d),
        statuses=d.status.value_counts().to_dict(),original_documents=len(rows),automatic_entitlement_admissions=0,
        new_fits=0,new_backtests=0,stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in [fieldbook,originals]},source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Unresolved reorganization holder inventory',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['fieldbook','originals','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.fieldbook,a.originals,a.output)
