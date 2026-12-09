"""Bind five dated issuer distributions to eligible-holder receivables."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest
from overlay_legacy_implementation_terms import MISSING, append_fields


# Rate in issuer units, denominator, explicit exclusion of both types of new shares.
SPECS={
 'sh.600738':('2019-12-09','每股现金红利0.30233元','0.30233',1,'不送股、不进行资本公积金转增股本','22,472,240'),
 'sz.000157':('2019-08-05','每10股派发现金红利人民币2.5元','2.5',10,'不送红股，不以公积金转增股本','H股股东分配方案另行实施'),
 'sz.000738':('2013-06-14','每10股合计派0.620000元人民币现金','0.620000',10,None,'2012年年度权益分派及2013年中期权益分派合并实施方案'),
 'sz.002033':('2010-05-10','每10股派发现金红利1.50元人民币','1.50',10,None,'（持股1700万股）以外的本公司全体股东'),
 'sh.600900':('2016-07-19','每股派发现金红利0.40元','0.40',1,None,'每股派发现金红利0.12946'),
}


def check_source(row,text):
    day,clause,amount,divisor,zero,scope=SPECS[row['instrument_id']]
    compact=re.sub(r'\s+','',text)
    if (day!=row['ex_date'] or day!=row['cohort_trade_date'] or row['registration_date']>=day
            or row['scheduled_payment_date']!=day or row['notice_date']>row['registration_date']
            or clause not in compact or scope not in compact or clause!=row['literal_amount']
            or (zero is not None and zero not in compact) or (zero is not None)!=(row['stock_zero_explicit']=='True')
            or row['currency']!='CNY' or Decimal(row['gross_cash_per_eligible_share'])!=Decimal(amount)/divisor):
        raise ValueError('Issuer plan, date, scoped cash amount or explicit zero-share wording mismatched')
    return zero is not None


def run(base, packet, output):
    if output.exists():raise ValueError('Use a fresh cash overlay')
    for folder in [packet,base]:validate_files(folder)
    data={}
    headers={}
    for name in ['event_decisions','literal_actual_holder_terms','source_plan_terms']:
        path=base/(name+'.csv')
        data[name]=pd.read_csv(path,dtype=str,keep_default_na=False)
        with path.open(encoding='utf-8-sig') as f: headers[name]=next(csv.reader(f))
    events=data['event_decisions'].copy()
    rows=pd.read_csv(packet/'literal_cash_terms.csv',dtype=str,keep_default_na=False)
    rows=rows.loc[rows.same_day.eq('True')]
    if len(rows)!=5 or set(rows.instrument_id)!=set(SPECS):raise ValueError('Missing or duplicate ordinary cash target')
    terms=[];plans=[];changed=[]
    for r in rows.to_dict('records'):
        code=r['instrument_id'];day=r['ex_date'];path=Path(r['original_pdf'])
        if digest(path)!=r['original_sha256'] or digest(Path(r['text_path']))!=r['text_sha256']:
            raise ValueError('Issuer source original or text changed')
        zero=check_source(r,subprocess.check_output(['pdftotext','-layout',path,'-']).decode())
        idx=events.index[events.instrument_id.eq(code)&events.trade_date.eq(day)]
        if len(idx)!=1 or events.loc[idx[0],'status']!=MISSING:raise ValueError('Base case missing or previously adjudicated')
        cash=r['gross_cash_per_eligible_share'];classes=[]
        if code=='sh.600900':
            classes=[dict(scope='Pre-reorganization 16.5 billion and 2 billion placement shares',gross_cash_cny_per_share='0.40'),
                     dict(scope='3.5 billion asset-subscription shares of three named issuers shareholders',gross_cash_cny_per_share='0.12946')]
        updates=dict(documents=str(int(events.loc[idx[0],'documents'])+1),holder_record_date=r['registration_date'],
            holder_explicit_gross_cash_receivable_per_share=cash,holder_cash_currency='CNY',holder_cash_payment_date=r['scheduled_payment_date'],
            holder_cash_status='ISSUER_SCHEDULED_GROSS_RECEIVABLE_ONLY',holder_scope=r['holder_scope'],
            holder_source_article_codes=r['article_code'],holder_source_original_sha256=r['original_sha256'],
            holder_source_text_sha256=r['text_sha256'],full_historical_wealth_certified='False',account_level_rounding_certified='False',
            holder_scheme_grammar='ordinary_registered_holder_cash_only',holder_cash_classes_json=json.dumps(classes),
            holder_dates_scope=r['scope_limitations'])
        if zero:updates.update(status='EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION',unambiguous_actual_bonus='0',holder_total_shares_per_10='0',holder_ratio_per_existing_share='0')
        for col,value in updates.items():
            events.loc[idx,col]=value
            if col+'.1' in events:events.loc[idx,col+'.1']=value
        term=dict(instrument_id=code,trade_date=day,article_code=r['article_code'],notice_date=r['notice_date'],
            pdf_url=r['original_url'],pdf_sha256=r['original_sha256'],text_sha256=r['text_sha256'],source_pdf_path=str(path),
            source_text_path=r['text_path'],holder_scope=r['holder_scope'],holder_scheme_grammar=updates['holder_scheme_grammar'],
            actual_floating_bonus='0' if zero else '',literal_share_terms_json='[]',original_holder_stock_exclusions_json=json.dumps(
                [SPECS[code][4]] if zero else [],ensure_ascii=False),explicit_gross_cash_receivable_per_share=cash,
            cash_status=updates['holder_cash_status'],holder_cash_classes_json=json.dumps(classes),effective_dates=day,
            actual_holder_cash_verified='False',cash_receipt_date_verified='False',share_delivery_date_verified='False',
            contemporaneous_download_receipt_proved='False',may_use_as_order_time_evidence='False',
            company_total_capital_is_not_holder_entitlement='True',full_physical_account_admission='False')
        for col in list(term):
            if col+'.1' in data['literal_actual_holder_terms']:term[col+'.1']=term[col]
        terms.append(term)
        plans.append(dict(instrument_id=code,trade_date=day,article=r['article_code'],source_original_sha256=r['original_sha256'],
            source_text_sha256=r['text_sha256'],source_original_path=str(path),source_text_path=r['text_path'],
            gross_cash_cny_per_old_share=cash,scheduled_cash_payment_date=r['scheduled_payment_date'],holder_cash_classes_json=json.dumps(classes),
            source_manifest_sha256=digest(packet/'manifest.json'),status=updates.get('status',MISSING),direct_new_shares_per_old_share='0' if zero else '',
            source_limitation=r['scope_limitations'],holder_scope=r['holder_scope']))
        changed.append((code,day))
    old=data['event_decisions'];same=~pd.MultiIndex.from_frame(old[['instrument_id','trade_date']]).isin(changed)
    pd.testing.assert_frame_equal(old.loc[same],events.loc[same,old.columns])
    output.mkdir()
    frames={'event_decisions':events,'literal_actual_holder_terms':append_fields(data['literal_actual_holder_terms'],terms),
            'source_plan_terms':append_fields(data['source_plan_terms'],plans)}
    for name,frame in frames.items():
        hdr=headers[name];frame.to_csv(output/(name+'.csv'),index=False,header=hdr+list(frame.columns[len(hdr):]))
    summary=dict(events=len(events),literal_holder_term_rows=len(frames['literal_actual_holder_terms']),
        changed_keys=changed,base_version=base.name,base_manifest_sha256=digest(base/'manifest.json'),source_manifest_sha256=digest(packet/'manifest.json'),
        current_event_status_counts=events.status.value_counts().to_dict(),explicit_zero_stock_cases=2,new_cash_receivable_cases=5,
        cash_receipt_proven=False,full_historical_wealth_certified=False,physical_account_admission=False,new_fits=0,new_backtests=0,strategy_test_state='SEALED')
    write(output/'summary.json',summary)
    (output/'source_code').mkdir()
    for script in [Path(__file__),Path(__file__).with_name('overlay_legacy_implementation_terms.py')]:
        (output/'source_code'/script.name).write_bytes(script.read_bytes())
    write(output/'manifest.json',dict(files={str(f.relative_to(output)):digest(f) for f in output.rglob('*') if f.is_file()}))
    validate_files(output)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','packet','output']:p.add_argument('--'+k,type=Path,required=True)
    print(json.dumps(run(**vars(p.parse_args())),ensure_ascii=False))
