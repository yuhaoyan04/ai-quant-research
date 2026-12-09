"""Add dated original-holder stock or cash terms from nine 2006 issuer disclosures."""
import argparse
import csv
from datetime import date
from decimal import Decimal
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest

CASES = {
    '600293': ('17498105','2006-06-15','2006-06-19','流通股股东每10股获得(6.5)股转增股份'),
    '600312': ('17103172','2006-05-18','2006-05-22','全体流通股股东每10股转增股票(5.218)股'),
    '600333': ('19646793','2006-12-20','2006-12-22','流通股股东每10股获得定向转增股票(3.4)股'),
    '600335': ('19309446','2006-12-06','2006-12-08','流通股股东获得每10股转增(6.1)股的股份'),
    '600353': ('18530368','2006-10-25','2006-10-27','每持有10股流通股将获得(4.3)股的转增股份'),
    '600369': ('17742399','2006-07-19','2006-07-21','流通股股东获得每10股转增(10)股的股份'),
    '600596': ('16855902','2006-04-07','2006-04-11','流通股股东每持有10股可获得转增股份(5.7)股'),
    '600987': ('17123718','2006-05-23','2006-05-25','流通股股东每持有10股流通股可获得(4.8)股的转增股份'),
}
CASH = '000959'
MISSING = 'CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS'
STOCK = 'UNAMBIGUOUS_FLOATING_SHARE_RATIO'


def norm(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',s))


def chinese(day):
    d=date.fromisoformat(day)
    return f'{d.year}年{d.month}月{d.day}日'


def stock_terms(code, text):
    _,record,day,pattern = CASES[code]
    s=norm(text)
    matched=re.search(pattern.replace('.',r'\.'),s)
    if (not matched or not re.search(r'证券代码[:：]?'+code,s[:700]) or '股权分置改革方案实施' not in s
            or re.search(r'股权登记日(?:为)?[:：]?'+chinese(record),s) is None
            or '上市日:'+chinese(day) not in s):
        raise ValueError('No direct registered floating-holder stock term and dates for this security')
    return matched[1],matched[0]


def cash_terms(final, preliminary):
    before,after=norm(preliminary),norm(final)
    if ('000959' not in before[:400] or '000959' not in after[:400] or '2005年度最终分红派息情况' not in after
            or '本年度不实行资本公积金转增股本' not in before
            or '除息日为2006年4月5日' not in before or '2006年4月4日为公司分红派息登记日' not in after
            or '无限售条件流通股东的股息于2006年4月5日' not in before):
        raise ValueError('Missing final cash, issuer, or initial dated payment terms')
    match=re.search(r'全体股东每10股派现金人民币(2\.999990)元\(含税',after)
    if not match:
        raise ValueError('Missing finalized gross cash ratio')
    return str(Decimal(match[1])/10)


class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
    def handle_data(self,data):
        self.parts.append(data)


def source(packet, notices, code, article):
    matches=[row for row in notices if row['article']==article and row['code']==code]
    if len(matches)!=1:
        raise ValueError('Ambiguous issuer document identity')
    r=matches[0]
    query=json.loads((packet/(code+'-query-response.bin')).read_bytes())
    match=[j for j in query['announcements'] if str(j['announcementId'])==article and j['secCode']==code]
    if len(match)!=1 or r['url']!='https://static.cninfo.com.cn/'+match[0]['adjunctUrl'].lstrip('/'):
        raise ValueError('Original not in the scoped CNINFO API response')
    path=packet/r['file']
    if digest(path)!=r['sha256']:
        raise ValueError('Changed issuer original')
    if path.read_bytes().startswith(b'%PDF'):
        t=subprocess.check_output(['pdftotext','-layout',path,'-']).decode()
        if norm(t)!=norm(path.with_suffix('.txt').read_text()): raise ValueError('Text differs from issuer PDF')
    else:
        parser=HTMLText();parser.feed(path.read_bytes().decode('gb18030'))
        t=''.join(parser.parts)
    return r,t,path


def append_fields(frame, records):
    return pd.concat([frame,pd.DataFrame(records)],ignore_index=True).fillna('')


def run(base, packet, history, output):
    if output.exists(): raise ValueError('Use fresh directory')
    for folder in [base,packet]:validate_files(folder)
    events_file=base/'event_decisions.csv'
    events=pd.read_csv(events_file,dtype=str,keep_default_na=False)
    terms=pd.read_csv(base/'literal_actual_holder_terms.csv',dtype=str,keep_default_na=False)
    plans=pd.read_csv(base/'source_plan_terms.csv',dtype=str,keep_default_na=False)
    notices=json.loads((packet/'notices.json').read_text())
    old=events.copy();changed=[];literal=[];sources=[]
    for code in [*CASES,CASH]:
        share=code!=CASH
        instrument=('sh.' if share else 'sz.')+code
        if share: article,record,day,_=CASES[code]
        else: article,record,day='16848899','2006-04-04','2006-04-05'
        r,text,path=source(packet,notices,code,article)
        if day!=r['event'] or r['date']>day: raise ValueError('Document scope is later or another target')
        idx=events.index[events.instrument_id.eq(instrument)&events.trade_date.eq(day)]
        if len(idx)!=1 or events.loc[idx[0],'status']!=MISSING: raise ValueError('Unexpected base target')
        previous=pd.read_parquet(history,columns=['trade_date'],filters=[('instrument_id','=',instrument),
            ('trade_date','<',pd.Timestamp(day)),('trade_date','>=',pd.Timestamp(day)-pd.Timedelta(days=800)),('observed_trade','=',True)]).trade_date.max().strftime('%Y-%m-%d')
        if previous>record:raise ValueError('Registration precedes previous traded session')
        extra=[];payment='';cash='';per='';ratio='';words='';stock_items=[]
        if share:
            per,words=stock_terms(code,text);ratio=str(Decimal(per)/10)
            stock_items=[dict(bonus=float(ratio),printed_per_ten=per,printed_decimal_places=max(0,-Decimal(per).as_tuple().exponent),
                              kind='direct_capital_reserve_conversion_for_registered_float',source=words)]
            scope='登记日在册流通股股东';classification='registered_float_direct_capital_reserve_conversion'
        else:
            initial,prelim,initial_path=source(packet,notices,code,'16627411')
            cash=cash_terms(text,prelim)
            extra=[dict(article=initial['article'],url=initial['url'],original_sha256=digest(initial_path))]
            scope='登记日在册全体股东；无限售流通股现金由托管证券商代派；限售股由发行人自行派发'
            classification='final_gross_cash_no_stock_amount_inferred';payment=day
        changed.append((instrument,day))
        update=dict(documents=str(int(events.loc[idx[0],'documents'])+1+len(extra)),holder_record_date=record,
            holder_source_article_codes=','.join([article]+[q['article'] for q in extra]),holder_source_original_sha256=digest(path),
            holder_source_text_sha256=digest(path.with_suffix('.txt')),holder_scope=scope,holder_scheme_grammar=classification,
            full_historical_wealth_certified='False',account_level_rounding_certified='False')
        if share:update.update(status=STOCK,unambiguous_actual_bonus=ratio,holder_ratio_per_existing_share=ratio,
            holder_capital_reserve_shares_per_10=per,holder_total_shares_per_10=per,holder_new_shares_list_date=day,
            holder_share_components_json=json.dumps(stock_items,ensure_ascii=False))
        else:update.update(holder_explicit_gross_cash_receivable_per_share=cash,holder_cash_currency='CNY',
            holder_cash_status='ISSUER_FINAL_GROSS_RECEIVABLE_ONLY',holder_cash_payment_date=payment)
        for col,val in update.items():
            events.loc[idx,col]=val
            if col+'.1' in events:events.loc[idx,col+'.1']=val
        term=dict(instrument_id=instrument,trade_date=day,previous_date=previous,article_code='CNI'+article,notice_date=r['date'],
            pdf_url=r['url'],pdf_sha256=digest(path),text_sha256=digest(path.with_suffix('.txt')),source_pdf_path=str(path),
            source_text_path=str(path.with_suffix('.txt')),holder_scope=scope,holder_scheme_grammar=classification,
            actual_floating_bonus=ratio,literal_share_terms_json=json.dumps(stock_items,ensure_ascii=False),original_holder_stock_exclusions_json='[]',
            explicit_gross_cash_receivable_per_share=cash,cash_status='GROSS_RECEIVABLE_ONLY' if cash else 'NO_CASH_INFERRED',
            effective_dates=day,actual_holder_cash_verified='False',cash_receipt_date_verified='False',share_delivery_date_verified='False',
            contemporaneous_download_receipt_proved='False',may_use_as_order_time_evidence='False',company_total_capital_is_not_holder_entitlement='True',
            full_physical_account_admission='False',share_ratio_ambiguous='False' if share else '')
        for name in list(term):
            if name+'.1' in terms:term[name+'.1']=term[name]
        literal.append(term)
        sources.append(dict(instrument_id=instrument,trade_date=day,article='CNI'+article,status=update.get('status',MISSING),
           source_original_path=str(path),source_text_path=str(path.with_suffix('.txt')),source_original_sha256=digest(path),
           source_text_sha256=digest(path.with_suffix('.txt')),source_manifest_sha256=digest(packet/'manifest.json'),
           direct_new_shares_per_old_share=ratio,direct_share_components_json=json.dumps(stock_items,ensure_ascii=False),
           gross_cash_cny_per_old_share=cash,scheduled_cash_payment_date=payment,additional_cash_sources_json=json.dumps(extra),
           source_limitation='Issuer scheduled payment is not proof of credit to a holder account'))
    keys=set(changed)
    same=~pd.MultiIndex.from_frame(old[['instrument_id','trade_date']]).isin(keys)
    pd.testing.assert_frame_equal(events.loc[same,old.columns],old.loc[same])
    out_terms=append_fields(terms,literal);out_plans=append_fields(plans,sources)
    output.mkdir()
    for name,frame in [('event_decisions',events),('literal_actual_holder_terms',out_terms),('source_plan_terms',out_plans)]:
        # Old bundles contain repeated columns. Preserve their labels and old cell content.
        with (base/(name+'.csv')).open(encoding='utf-8-sig') as f:hdr=next(csv.reader(f))
        frame.to_csv(output/(name+'.csv'),index=False,header=hdr+list(frame.columns[len(hdr):]))
    summary=dict(schema='actual_holder_entitlement_overlay_legacy_issuer_notices',base_version=base.name,
        base_manifest_sha256=digest(base/'manifest.json'),source_manifest_sha256=digest(packet/'manifest.json'),
        events=len(events),literal_holder_term_rows=len(out_terms),current_event_status_counts=events.status.value_counts().to_dict(),
        changed_keys=changed,positive_share_cases=8,cash_receivable_only_cases=1,
        cash_receipt_proven=False,full_historical_wealth_certified=False,physical_account_admission=False,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED')
    write(output/'summary.json',summary)
    (output/'source_code').mkdir();(output/'source_code'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    validate_files(output)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['base','packet','history','output']:p.add_argument('--'+key,type=Path,required=True)
    print(json.dumps(run(**vars(p.parse_args())),ensure_ascii=False))
