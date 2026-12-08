"""Verify explicitly scoped actual-holder fields in differential distributions."""
import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_paths import INDEX
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_cash_notices import explicit_distribution_date_roles
from index_build.history_distributions import cash_per_share_from_explicit_clause,closed_per_ten_plan,distribution_terms
from index_build.sources import digest


def compact(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).replace('，','').replace(',','')


def run(annotations,observations,authorization,output):
    if output.exists():raise ValueError('Use fresh literal-allocation evidence')
    spec=json.loads(annotations.read_text());rows=spec['records']
    authorized_quality_historical_rows('{"rows":[]}',['rows'],min(r['ex_date'] for r in rows),max(r['ex_date'] for r in rows),json.loads(authorization.read_text()))
    validate_files(observations);vendor=defaultdict(list);keys={(r['instrument_id'],r['ex_date']) for r in rows}
    if len(keys)!=len(rows):raise ValueError('Duplicate annotation events')
    for line in (observations/'source_observations.jsonl').read_text().splitlines():
        v=json.loads(line)
        if (v['instrument_id'],v['ex_date']) in keys:vendor[(v['instrument_id'],v['ex_date'])].append(v)
    roots={};records=[];versions=[];allocations=[];original_vendor=[]
    for r in rows:
        root=(INDEX/r['original_source']).resolve()
        if not root.is_relative_to(INDEX.resolve()):raise ValueError('Unscoped original source path')
        if root not in roots:
            validate_files(root);roots[root]=(pd.read_csv(root/'notices.csv'),pd.read_csv(root/'document_receipts.csv').set_index('article_code'))
        notices,receipts=roots[root];meta=receipts.loc[r['article_code']]
        identity=notices.loc[notices.article_code.eq(r['article_code'])&notices.instrument_id.eq(r['instrument_id'])]
        if len(identity)!=1 or identity.iloc[0].notice_date!=r['notice_date'] or meta.status!='CAPTURED':raise ValueError('Original notice metadata mismatch')
        pdf=root/'pdf'/f'{r["article_code"]}.pdf';text=root/'text'/f'{r["article_code"]}.txt'
        if digest(pdf)!=r['pdf_sha256'] or digest(text)!=r['text_sha256'] or meta.document_sha256!=r['pdf_sha256']:raise ValueError('Annotation original changed')
        body=compact(text.read_text());first=compact(text.read_text().split('\f',1)[0])
        if not re.search(r'(?<!\d)'+r['instrument_id'][3:]+r'(?!\d)',first):raise ValueError('Unverified original issuer')
        clause=compact(r['actual_cash_clause']);cash=Decimal(r['cash_per_share']);bonus=Decimal(r['bonus_per_share'])
        if clause not in body:raise ValueError('Cash allocation clause absent from original')
        if cash:
            if cash_per_share_from_explicit_clause(clause)!=cash:raise ValueError('Primary cash unit or amount mismatch')
            scope=r.get('required_holder_scope_phrase')
            if scope and compact(scope) not in clause:raise ValueError('Cash clause does not establish the annotated eligible-holder scope')
        elif clause!='不派发现金红利':raise ValueError('Zero cash needs the literal no-cash declaration')
        selected=vendor[(r['instrument_id'],r['ex_date'])];stock_basis=None
        if bonus:
            stock_clause=compact(r['actual_stock_clause']);match=re.fullmatch(r'每10股转增(\d+(?:\.\d+)?)股',stock_clause)
            if not match or stock_clause not in body or Decimal(match[1])/10!=bonus:raise ValueError('Actual stock allocation not literally proved')
            if '向全体股东' not in body or '不送红股' not in body:raise ValueError('Capital-reserve transfer scope not proved')
            stock_basis='actual_eligible_holder_reserve_transfer_not_total_capital_dilution'
        else:
            zero=compact(r.get('zero_stock_clause') or '')
            permitted={'本次权益分派无送转股份','仅进行现金分红','不实施送股或以资本公积金转增股本','不送股不转增'}
            if zero and zero in permitted and zero in body:stock_basis='explicit_primary_cash_only_or_no_share_allocation'
            else:
                independent=[]
                for v in selected:
                    plan=closed_per_ten_plan(v.get('plan'))
                    if plan and plan['stock']==0 and plan['reserve']==0:independent.append(v['source_kind'])
                scheme=re.search(r'\(1\)(?:本次)?差异化分红方案[:：]?(.*?)(?=\(2\))',body)
                if ('cninfo' not in independent or scheme is None or not any(k in scheme[1] for k in ['全体股东','每股派发现金红利']) or
                    re.search(r'每(?:10)?股(?:送|转增)\d',scheme[1])):raise ValueError('Zero stock not established by the whole primary scheme and independent cash-only plan')
                stock_basis='complete_actual_primary_cash_scheme_plus_independent_CNINFO_cash_only_plan'
        dates=explicit_distribution_date_roles(text.read_text())
        if dates['ex_date']!=r['ex_date'] or dates['registration_date'] is None or r['notice_date']>dates['registration_date']:
            raise ValueError('Primary registration/ex date roles not proved before registration')
        for field in ['share_credit_date','share_listing_date']:
            if r.get(field) and dates[field]!=r[field]:raise ValueError('Stock credit/listing role not literally proved')
        terms=distribution_terms(dict(dividOperateDate=dates['ex_date'],dividRegistDate=dates['registration_date'],
            dividPayDate=dates['cash_payment_date'],dividStockMarketDate=dates['share_listing_date'],
            dividCashPsBeforeTax=str(cash),dividStocksPs=str(bonus),dividReserveToStockPs='0'))
        if not terms['complete_dated_fields']:raise ValueError('Incomplete actual allocation dates')
        records.append(dict(instrument_id=r['instrument_id'],**terms,share_credit_date=dates['share_credit_date'],
            actual_cash_source_clause=r['actual_cash_clause'],actual_stock_source_basis=stock_basis,
            holder_scope=r['holder_scope'],source_article=r['article_code'],source_pdf_sha256=r['pdf_sha256'],
            source_text_sha256=r['text_sha256'],primary_notice_date=r['notice_date'],original_url=meta.document_url,
            stock_type=r.get('stock_type'),source_annotation_sha256=digest(annotations),
            raw_vendor_fields_retained=True,full_physical_account_admission=False))
        for field in ['cash_payment_date','share_credit_date','share_listing_date','registration_date']:
            for value in sorted({str(v[field]) for v in selected if v.get(field)}):
                if value!=str(dates[field]):versions.append(dict(instrument_id=r['instrument_id'],ex_date=r['ex_date'],field=field,
                    vendor_value=value,primary_value=dates[field],basis='literal_role_in_identified_current_implementation_original'))
        original_vendor.extend(selected)
        for v in selected:
            raw_cash=v.get('cash');raw_stock=v.get('stock');raw_reserve=v.get('reserve')
            if raw_cash is not None and Decimal(str(raw_cash))!=cash:
                allocations.append(dict(instrument_id=r['instrument_id'],ex_date=r['ex_date'],field='cash_per_share',
                    vendor_value=raw_cash,primary_actual_value=str(cash),source_kind=v['source_kind'],source_file_sha256=v['source_file_sha256']))
            if raw_stock is not None and raw_reserve is not None and str(raw_stock).strip() and str(raw_reserve).strip():
                total=Decimal(str(raw_stock))+Decimal(str(raw_reserve))
                if total!=bonus:allocations.append(dict(instrument_id=r['instrument_id'],ex_date=r['ex_date'],field='bonus_per_share',
                    vendor_value=str(total),primary_actual_value=str(bonus),source_kind=v['source_kind'],source_file_sha256=v['source_file_sha256']))
    output.mkdir(parents=True);f=pd.DataFrame(records)
    f.to_csv(output/'reviewed_actual_fields.csv',index=False);f.to_json(output/'reviewed_actual_fields.jsonl',orient='records',lines=True,force_ascii=False)
    pd.DataFrame(original_vendor).to_json(output/'original_vendor_observations.jsonl',orient='records',lines=True,force_ascii=False)
    pd.DataFrame(versions).to_csv(output/'vendor_date_disagreements_retained.csv',index=False)
    pd.DataFrame(allocations).to_csv(output/'vendor_allocation_disagreements_retained.csv',index=False)
    (output/'source_code').mkdir()
    for path in [Path(__file__),annotations,Path(__import__('index_build.history_cash_notices',fromlist=['x']).__file__),Path(__import__('index_build.history_distributions',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'summary.json',dict(scope='isolated_literal_actual_eligible_holder_differential_allocation_fields',events=len(f),
        statuses={'PRIMARY_ACTUAL_SHAREHOLDER_FIELDS_REVIEWED':len(f)},source_annotation_hashes={annotations.name:digest(annotations)},
        primary_sources={root.name:digest(root/'manifest.json') for root in roots},source_observations_manifest_sha256=digest(observations/'manifest.json'),
        full_physical_account_admission=False,original_prices_changed=False,stock_or_portfolio_returns_computed=0,
        factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED',authorization_sha256=digest(authorization),
        source_code_sha256=digest(Path(__file__)),
        parser_sha256=digest(Path(__import__('index_build.history_cash_notices',fromlist=['x']).__file__)),
        field_validator_sha256=digest(Path(__import__('index_build.history_distributions',fromlist=['x']).__file__))))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Literal actual differential allocation fields',len(f),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['annotations','observations','authorization','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.annotations,a.observations,a.authorization,a.output)
