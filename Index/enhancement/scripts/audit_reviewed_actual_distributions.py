"""Verify existing primary shareholder-allocation annotations against originals.

Only company-action metadata is read. Superseded vendor fields are archived,
not averaged into final physical entitlements or fitted to observed prices.
"""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd
from collect_full_history_evidence import write
from index_paths import WORKSPACE
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_distributions import cash_per_share_from_explicit_clause,closed_per_ten_plan,distribution_terms
from index_build.sources import digest


def compact(text):return re.sub(r'\s+','',unicodedata.normalize('NFKC',text)).replace('，','').replace(',','')


def run(reconciled,authorization,output):
    if output.exists():raise ValueError('Use a fresh reviewed primary-field audit')
    a=json.loads(authorization.read_text());authorized_quality_historical_rows('{"rows":[]}',['rows'],'2025-01-01','2026-11-25',a)
    base=WORKSPACE/'A-Share';sources=base/'data/processed/a_share_final_holdout_v66/sources'
    observations=pd.read_json(reconciled/'source_observations.jsonl',lines=True)
    output.mkdir(parents=True);rows=[];vendor_rows=[];source_hashes={}
    for file in ['actual_distribution_reviews.json','actual_distribution_reviews_extra.json']:
        path=sources/file;source_hashes[str(path)]=digest(path)
        # These JSON records contain company-action annotations only.
        for r in json.loads(path.read_text())['records']:
            pdf=base/r['pdf_path'];text=base/r['text_path']
            if digest(pdf)!=r['pdf_sha256'] or digest(text)!=r['text_sha256']:raise ValueError('Changed reviewed issuer original')
            body=compact(text.read_text());clause=compact(r['actual_clause']);cash=cash_per_share_from_explicit_clause(clause)
            if clause not in body or cash is None or cash!=Decimal(r['cash_per_share']):raise ValueError('Actual cash annotation not established by literal source')
            if not re.search(r'(?<!\d)'+r['code'][3:]+r'(?!\d)',body[:2000]):raise ValueError('Original issuer identity mismatch')
            selected=observations.loc[observations.instrument_id.eq(r['code'])&observations.ex_date.eq(r['ex_date'])]
            bonus=Decimal(r['stock_per_share']);stock_basis=None
            if bonus:
                needle=compact(r.get('stock_clause') or '');m=re.fullmatch(r'每10股转增(\d+(?:\.\d+)?)股',needle)
                if not m or needle not in body or Decimal(m[1])/10!=bonus:raise ValueError('Actual share annotation not established by literal source')
                stock_basis='explicit_actual_per_ten_stock_clause'
            else:
                explicit_zero=bool(re.search(r'(?:全部为|仅进行)现金分红|不进行资本公积(?:金)?转增股本和送红股|不送红股[^。]{0,30}不(?:以|进行)(?:资本)?公积金转增股本',body))
                # A complete declared cash-only scheme can corroborate the
                # stock component separately from a disputed cash total.
                independent_zero=[]
                for v in selected.to_dict('records'):
                    p=closed_per_ten_plan(v.get('plan'))
                    if p is not None and p['stock']==0 and p['reserve']==0:independent_zero.append(v['source_kind'])
                if explicit_zero:stock_basis='issuer_explicit_cash_only_or_no_stock_allocation'
                elif 'cninfo' in independent_zero and ('分配方案' in body and '现金红利' in body):
                    stock_basis='entire_primary_cash_scheme_and_complete_independent_CNINFO_cash_only_legs'
                else:raise ValueError('Zero stock allocation not established by complete primary scheme')
            dates={key:set(selected[key].dropna().astype(str)) if key in selected else set() for key in ['registration_date','cash_payment_date','share_listing_date','share_credit_date']}
            date_checks={}
            for key,review_key in [('registration_date','record_date'),('cash_payment_date','pay_date'),('share_listing_date','stock_listing_date'),('share_credit_date','stock_credit_date')]:
                value=r.get(review_key)
                if value is None:continue
                # Both a dated calendar field and the primary document's date
                # are required. The original annotation retains its field role.
                y,m,d=map(int,value.split('-'));present=bool(re.search(rf'{y}(?:年|/|-|\.)(?:0?{m})(?:月|/|-|\.)(?:0?{d})(?:日)?',body))
                date_checks[key]=present and value in dates[key] and dates[key]=={value}
            if not all(date_checks.values()):raise ValueError('Primary dated annotation conflicts with captured calendar roles')
            terms=distribution_terms(dict(dividOperateDate=r['ex_date'],dividRegistDate=r['record_date'],dividPayDate=r['pay_date'],
                dividStockMarketDate=r.get('stock_listing_date'),dividCashPsBeforeTax=str(cash),dividStocksPs=str(bonus),dividReserveToStockPs='0'))
            if not terms['complete_dated_fields']:raise ValueError('Incomplete reviewed primary fields')
            rows.append(dict(instrument_id=r['code'],**terms,share_credit_date=r.get('stock_credit_date'),
                status='PRIMARY_ACTUAL_SHAREHOLDER_FIELDS_REVIEWED',actual_cash_source_clause=r['actual_clause'],actual_stock_source_basis=stock_basis,
                primary_notice_date=r['notice_date'],source_pdf_sha256=r['pdf_sha256'],source_text_sha256=r['text_sha256'],
                source_annotation_sha256=digest(path),date_role_checks=date_checks,holder_scope='ordinary_public_A_shareholder_not_named_self_distributing_large_holder',
                conflicting_vendor_fields_retained=True,full_physical_account_admission=False))
            vendor_rows.extend(selected.to_dict('records'))
    f=pd.DataFrame(rows);f.to_json(output/'reviewed_actual_fields.jsonl',orient='records',lines=True,force_ascii=False)
    f.to_csv(output/'reviewed_actual_fields.csv',index=False);pd.DataFrame(vendor_rows).to_json(output/'original_vendor_observations.jsonl',orient='records',lines=True,force_ascii=False)
    write(output/'summary.json',dict(events=len(f),statuses=f.status.value_counts().to_dict(),source_annotation_hashes=source_hashes,
        reviewed_fields_do_not_replace_original_vendor_rows=True,source_reconciled_manifest_sha256=digest(reconciled/'manifest.json'),
        full_physical_account_admission=False,stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',authorization_sha256=digest(authorization),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Reviewed actual shareholder fields',len(f),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['reconciled','authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.reconciled,a.authorization,a.output)
