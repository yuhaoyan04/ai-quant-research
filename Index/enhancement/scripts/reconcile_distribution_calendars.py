"""Reconcile company-action fields only, without reserved labels or returns."""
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
from index_build.bounded_json import authorized_quality_historical_rows,bounded_historical_rows
from index_build.history_distributions import reconcile_distribution_observations,compose_distribution_fields,issuer_distribution_fields
from index_build.sources import digest


def scaled(value):
    if value is None or pd.isna(value) or str(value).strip()=='':return None
    return str(Decimal(str(value))/10)


def ds(value):
    if value is None or pd.isna(value) or str(value).strip()=='':return None
    return str(value)[:10]


def first_page_legal_names(text):
    first=unicodedata.normalize('NFKC',text.split('\f',1)[0])
    lines=[re.sub(r'\s+','',line) for line in first[:900].splitlines()]
    return {line for line in lines if re.fullmatch(r'[A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司',line)}


def run(sdk,calendars,inventory,authorization,output,supplements=(),issuer_originals=None,crosswalk=None,text_variant=None,sdk_supplements=()):
    if output.exists():raise ValueError('Use a fresh reconciled-calendar version')
    f=pd.read_csv(inventory,float_precision='round_trip')
    a=json.loads(authorization.read_text())
    start=f.trade_date.min();end=f.trade_date.max()
    if end<'2025-01-01':
        bounded_historical_rows('{"rows":[]}',['rows'],start,end)
        permission_basis='existing_pre2025_history_data_repair_scope'
    else:
        authorized_quality_historical_rows('{"rows":[]}',['rows'],start,end,a)
        permission_basis='explicit_isolated_reserved_market_quality_authorization'
    roots=[sdk,*sdk_supplements,calendars,*supplements]+([issuer_originals] if issuer_originals else [])+([text_variant] if text_variant else [])
    for root in roots:validate_files(root)
    output.mkdir(parents=True)
    observations=defaultdict(list);source_records=[];hashes={};start=f.trade_date.min();end=f.trade_date.max()
    def add(code,record,path):
        if record['ex_date'] is None:return
        if not start<=record['ex_date']<=end:return
        if path not in hashes:hashes[path]=digest(path)
        item=dict(instrument_id=code,**record,source_file=str(path),source_file_sha256=hashes[path])
        observations[(code,record['ex_date'])].append(item);source_records.append(item)
    sdk_paths=[p for root in [sdk,*sdk_supplements] for p in sorted((root/'records').glob('*.json'))]
    for p in sdk_paths:
        raw=json.loads(p.read_text())
        if raw['status']!='CAPTURED':continue
        for values in raw['rows']:
            if len(values)!=len(raw['fields']):raise ValueError('Malformed SDK row')
            r=dict(zip(raw['fields'],values))
            add(raw['instrument_id'],dict(source_kind='baostock',plan=r.get('dividCashStock'),
                cash=r.get('dividCashPsBeforeTax'),stock=r.get('dividStocksPs'),reserve=r.get('dividReserveToStockPs'),
                ex_date=ds(r.get('dividOperateDate')),registration_date=ds(r.get('dividRegistDate')),
                cash_payment_date=ds(r.get('dividPayDate')),share_listing_date=ds(r.get('dividStockMarketDate'))),p)
    cn_paths=[p for root in [calendars,*supplements] for p in sorted((root/'projected/cninfo').glob('*.json'))]
    for p in cn_paths:
        raw=json.loads(p.read_text())
        for r in raw['records']:
            add(raw['code'],dict(source_kind='cninfo',plan=r.get('F007V'),cash=scaled(r.get('F012N')),
                stock=scaled(r.get('F010N')),reserve=scaled(r.get('F011N')),leg_type=r.get('F044V'),
                leg_id=str((r.get('F044V'),r.get('F001V'))),ex_date=ds(r.get('F020D')),
                registration_date=ds(r.get('F018D')),cash_payment_date=ds(r.get('F023D')),share_credit_date=ds(r.get('F025D'))),p)
    sina_paths=[p for root in [calendars,*supplements] for p in sorted((root/'projected/sina_calendar').glob('*.json'))]
    for p in sina_paths:
        raw=json.loads(p.read_text())
        for r in raw['records']:
            add(raw['code'],dict(source_kind='sina',plan=None,cash=scaled(r.get('cash_per_ten')),
                stock=scaled(r.get('bonus_per_ten')),reserve=scaled(r.get('reserve_per_ten')),
                ex_date=ds(r.get('ex_date')),registration_date=ds(r.get('record_date')),share_listing_date=ds(r.get('stock_listing_date'))),p)
    bulk=calendars/'implemented_plan_profiles.parquet'
    for r in pd.read_parquet(bulk).to_dict('records'):
        if r['ASSIGN_PROGRESS']!='实施分配':raise ValueError('Unimplemented dividend in implemented source')
        add(r['instrument_id'],dict(source_kind='eastmoney',plan=r.get('IMPL_PLAN_PROFILE'),
            cash=scaled(r.get('PRETAX_BONUS_RMB')),stock=scaled(r.get('BONUS_RATIO')),reserve=scaled(r.get('IT_RATIO')),
            ex_date=ds(r.get('EX_DIVIDEND_DATE')),registration_date=ds(r.get('EQUITY_RECORD_DATE'))),bulk)
    issuer_reviews=[]
    if issuer_originals:
        if crosswalk is None:raise ValueError('Issuer originals require verified code identities')
        pairs=pd.read_csv(crosswalk,dtype=str);old=dict(zip(pairs.new_code,pairs.old_code))
        notices=pd.read_csv(issuer_originals/'notices.csv');receipts=pd.read_csv(issuer_originals/'document_receipts.csv').set_index('article_code')
        variants=pd.read_csv(text_variant/'document_receipts.csv').set_index('article_code') if text_variant else None
        anchors=defaultdict(lambda:defaultdict(list))
        for r in notices.drop_duplicates(['instrument_id','article_code']).itertuples(index=False):
            receipt=receipts.loc[r.article_code]
            if receipt.status!='CAPTURED':continue
            text=(issuer_originals/'text'/f'{r.article_code}.txt').read_text();first=text.split('\f',1)[0];code=r.instrument_id[3:]
            if any(re.search(r'(?<!\d)'+c+r'(?!\d)',first) for c in {code,old.get(code,code)}):
                for name in first_page_legal_names(text):anchors[r.instrument_id][name].append(r.article_code)
        for r in notices.drop_duplicates(['instrument_id','article_code']).itertuples(index=False):
            receipt=receipts.loc[r.article_code];path=issuer_originals/'text'/f'{r.article_code}.txt'
            result=None;reason='original_not_captured';identity_basis=None;paired=[]
            if receipt.status=='CAPTURED':
                text=path.read_text();first=text.split('\f',1)[0];code=r.instrument_id[3:]
                allowed={code,old.get(code,code)}
                direct=any(re.search(r'(?<!\d)'+c+r'(?!\d)',first) for c in allowed)
                paired=sorted({article for name in first_page_legal_names(text) for article in anchors[r.instrument_id].get(name,[])})
                if direct or paired:
                    identity_basis='original_security_code_or_official_crosswalk' if direct else 'exact_legal_name_paired_with_verified_original_code'
                    result=issuer_distribution_fields(text);reason='full_plan_parsed' if result else 'template_or_nonordinary_plan_requires_review'
                    if variants is not None and r.article_code in variants.index and variants.loc[r.article_code,'status']=='CAPTURED':
                        variant=variants.loc[r.article_code];alternative=text_variant/'text'/f'{r.article_code}.txt'
                        if variant.document_sha256!=receipt.document_sha256:raise ValueError('Text variant is from another original PDF')
                        raw=issuer_distribution_fields(alternative.read_text())
                        if raw is not None:
                            conflict=result is not None and any(result.get(k) is not None and raw.get(k) is not None and result[k]!=raw[k]
                                for k in ['cash','stock','reserve','ex_date','registration_date','cash_payment_date','share_listing_date','share_credit_date'])
                            if conflict:result=None;reason='conflicting_complete_text_extractions_require_review'
                            else:result=raw;path=alternative;reason='full_plan_parsed'
                else:reason='issuer_identity_not_yet_proved'
            if result is not None:
                result['document_url']=receipt.document_url;result['document_sha256']=receipt.document_sha256
                add(r.instrument_id,result,path)
            issuer_reviews.append(dict(instrument_id=r.instrument_id,article_code=r.article_code,status=reason,
                issuer_identity_basis=identity_basis,paired_original_articles=';'.join(paired)))
    events=[];results={}
    for (code,day),rows in sorted(observations.items()):
        result=reconcile_distribution_observations(rows);results[(code,day)]=result
        events.append(dict(instrument_id=code,ex_date=day,**{k:v for k,v in result.items() if k!='ex_date'},
            source_families=';'.join(sorted({r['source_kind'] for r in rows})),
            source_record_hashes=';'.join(sorted({r['source_file_sha256'] for r in rows}))))
    decisions=[]
    bycode=defaultdict(list)
    for (code,day),r in results.items():bycode[code].append((day,r))
    for r in f.itertuples(index=False):
        eligible=[v for day,v in bycode[r.instrument_id] if r.previous_actual_date<day<=r.trade_date]
        expected=None;difference=None;reason=None
        if not eligible:status='NO_ACTION_RECORD_NOT_ZERO_PROOF'
        elif not all(t['complete_dated_fields'] for t in eligible):status='SOURCE_FIELDS_OR_DATES_REQUIRE_REVIEW'
        else:
            try:
                composed=compose_distribution_fields(r.previous_actual_close,eligible)
                expected=composed['theoretical_reference'];difference=r.quoted_pre_close-expected
                status='CROSS_CHECKED_TERMS_EXPLAIN_REFERENCE' if abs(difference)<=.010001+2e-6*abs(r.previous_actual_close) else 'CROSS_CHECKED_ACTUAL_TERMS_QUOTED_REFERENCE_DIFFERS'
            except ValueError as e:status='ENTITLEMENT_SEQUENCE_REQUIRES_REVIEW';reason=str(e)
        decisions.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,previous_actual_date=r.previous_actual_date,
            previous_actual_close=r.previous_actual_close,quoted_pre_close=r.quoted_pre_close,dated_records=len(eligible),
            theoretical_reference=expected,reference_difference=difference,status=status,review_reason=reason,
            full_physical_account_admission=False,reference_override_admitted=False))
    event_frame=pd.DataFrame(events);decision_frame=pd.DataFrame(decisions)
    event_frame.to_json(output/'event_fields.jsonl',orient='records',lines=True,force_ascii=False)
    event_frame.to_csv(output/'event_fields.csv',index=False)
    pd.DataFrame(source_records).to_json(output/'source_observations.jsonl',orient='records',lines=True,force_ascii=False)
    decision_frame.to_csv(output/'connection_decisions.csv',index=False)
    pd.DataFrame(issuer_reviews).to_csv(output/'issuer_original_parse_reviews.csv',index=False)
    write(output/'summary.json',dict(scope='authorized_isolated_multisource_company_action_fields_only',
        events=len(events),event_statuses=event_frame.status.value_counts().to_dict(),connections=len(decisions),
        connection_statuses=decision_frame.status.value_counts().to_dict(),source_observations=len(source_records),
        original_blanks_preserved=True,share_credit_not_relabelled_as_listing=True,full_physical_account_admission=False,
        stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,
        strategy_outcomes_evaluated=0,strategy_test_state='SEALED',authorization_sha256=digest(authorization),
        market_date_permission_basis=permission_basis,
        source_manifests={str(p):digest(p/'manifest.json') for p in roots},inventory_sha256=digest(inventory),
        start=start,end=end,issuer_identity_crosswalk_sha256=digest(crosswalk) if crosswalk else None,
        source_code_sha256=digest(Path(__file__)),terms_code_sha256=digest(Path(__import__('index_build.history_distributions',fromlist=['x']).__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Reconciled corporate-action fields',event_frame.status.value_counts().to_dict(),decision_frame.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['sdk','calendars','inventory','authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--calendar-supplement',type=Path,action='append',default=[])
    p.add_argument('--sdk-supplement',type=Path,action='append',default=[])
    p.add_argument('--issuer-originals',type=Path);p.add_argument('--crosswalk',type=Path)
    p.add_argument('--text-variant',type=Path)
    a=p.parse_args();run(a.sdk,a.calendars,a.inventory,a.authorization,a.output,a.calendar_supplement,a.issuer_originals,a.crosswalk,a.text_variant,a.sdk_supplement)
