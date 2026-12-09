"""Apply six direct stock plans and preserve one separate in-suspension plan."""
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
from overlay_legacy_implementation_terms import MISSING, STOCK, append_fields, chinese, norm

# Article, registration, listing/resumption, clauses for each separate direct recipient leg.
ROWS={
 '57180693':('600225','2009-10-26','2009-10-28',[
     ('capital_reserve','全体流通股股东每10股定向转增{}股','1.8988790')]),
 '58151419':('600225','2010-07-14','2010-07-16',[
     ('capital_reserve','无限售流通股股东每10股定向转增{}股','0.9281361')]),
 '18264533':('600385','2006-09-08','2006-09-12',[
     ('capital_reserve','向流通股股东每10股定向转增股本{}股','1'),
     ('shares_transferred_by_nonfloating_holders','流通股股东每10股获送{}股','1.083')]),
 '18530805':('600697','2006-10-25','2006-10-27',[
     ('shares_transferred_by_nonfloating_holders','流通股股东每10股获付{}股公司股份','1'),
     ('capital_reserve','流通股股东每持有10股将获得{}股定向转增股份','2')]),
 '18543289':('600840','2006-10-26','2006-10-30',[
     ('shares_transferred_by_nonfloating_holders','流通股股东每10股获得{}股非流通股股东支付的股份','0.75'),
     ('capital_reserve','资本公积金向全体流通股东定向转增,每10股转增{}股','1')]),
 '17646214':('600883','2006-07-05','2006-07-07',[
     ('capital_reserve','全体流通股股东每10股定向转增{}股','3.737'),
     ('retained_profit_stock_dividend','全体流通股股东每10股定向送股{}股','2.263')]),
}
DETAILS={
 '57180693':('向滨海控股每10股定向转增0.8171627股','流通股股东每股获得了2.16元权益资产','相当于流通股股东每10股再获送1股'),
 '58151419':('以外的限售流通股股东每10股定向转增0.5636022股','除权日:2010年7月15日','新增无限售条件流通股份上市流通日:2010年7月16日'),
 '18264533':('流通股股东每10股获得股票为2.083股',),
 '18530805':('相当于1.727股的对价',),
 '18543289':('上述两项合计流通股每10股获得1.75股','相当于非流通股股东向流通股股东每10送1.27股','追送股份数量为6,442,025股'),
 '17646214':('合计向全体流通股股东每10股定向转增(送)6股','相当于每10股获送3.43股'),
}
NOTES={
 '57180693':'滨海控股0.8171627股/10属另一类。重组净资产权益每股2.16元不是现金应收，等价送股1股不重复计算。随后履行的补充承诺属于独立行动。',
 '58151419':'无限售股0.9281361股/10；公告列名的11户以外的限售股为0.5636022股/10。此次补充履约与2009方案分开。',
 '18264533':'公告合计2.083股/10按三位小数印刷，分别为转增及非流通股东支付。',
 '18530805':'1.727股/10为对价折算，不是直接交付的股数。',
 '18543289':'1.27股/10为折算对价。2006年度利润分配低于9,000万元时承诺追送6,442,025股，未认定本次触发或到账。',
 '17646214':'3.43股/10为送股折算。未分配利润为送股来源，不能计入现金应收。',
}


def parse_direct(article,text):
    code,record,day,legs=ROWS[article]
    s=norm(text)
    if (code not in s[:100] or not re.search(r'(?:股权)?登记日(?:为)?[:：]?'+chinese(record),s)
            or not re.search(r'上市(?:流通)?日:'+chinese(day),s) or not all(x in s for x in DETAILS[article])):
        raise ValueError('Wrong issuer, plan date, holder class or omitted comparison component')
    parts=[]
    for source,template,rate in legs:
        clause=template.format(rate)
        if clause not in s:
            raise ValueError('Direct beneficiary leg missing')
        parts.append(dict(classification=source,shares_per_ten=rate,source_clause=clause))
    return str(sum(Decimal(item['shares_per_ten']) for item in parts)),parts


def prior_only(plan,resumption):
    s,r=norm(plan),norm(resumption)
    required=['股份变更登记日为2011年6月1日','对价股份到账日为2011年6月2日',
              '流通股股东每10股可获得4股','非流通股股东共需支付股份总数为60,192,000股','公司股票仍处于暂停上市状态']
    if ('000620' not in s[:150] or '000620' not in r[:150] or not all(key in s for key in required)
            or '2011年7月8日起在深圳证券交易所恢复上市交易' not in r or '前收盘价为最近一次增发价,即2.27元/股' not in r):
        raise ValueError('Prior transfer and later resumption must be independently dated')
    return dict(record_date='2011-06-01',issuer_scheduled_credit_date='2011-06-02',
                share_transfer_per_ten='4',class_scope='登记日在册流通股股东',target_resumption='2011-07-08',
                resumption_displayed_issue_price='2.27',target_day_allocation_inferred=False,individual_receipt_proved=False)


def run(base,packet,output):
    if output.exists():raise ValueError('Fresh output required')
    for folder in [base,packet]:validate_files(folder)
    docs=json.loads((packet/'sources.json').read_text())
    if len(docs)!=8 or len({d['article'] for d in docs})!=8:raise ValueError('Eight unique originals required')
    sources={};facts={}
    for d in docs:
        query=json.loads((packet/d['query']).read_text())
        matches=[a for a in query['announcements'] if str(a['announcementId'])==d['article'] and a['secCode']==d['code']]
        f=packet/d['original']
        if (len(matches)!=1 or d['url']!='https://static.cninfo.com.cn/'+matches[0]['adjunctUrl'].lstrip('/') or digest(f)!=d['sha256']):
            raise ValueError('Lost CNINFO source binding')
        text=subprocess.check_output(['pdftotext','-layout',f,'-']).decode()
        if text!=f.with_suffix('.txt').read_text():raise ValueError('PDF text differs from original')
        sources[d['article']]=d;facts[d['article']]=text
    headers={};frames={}
    for name in ['event_decisions','literal_actual_holder_terms','source_plan_terms']:
        f=base/(name+'.csv');frames[name]=pd.read_csv(f,dtype=str,keep_default_na=False)
        with f.open(encoding='utf-8-sig') as stream:headers[name]=next(csv.reader(stream))
    old=frames['event_decisions'];events=old.copy();terms=[];plans=[];keys=[]
    for article in [*ROWS,'59493312']:
        d=sources[article];code=d['code'];day=d['target'];instrument=('sz.' if code=='000620' else 'sh.')+code
        if article in ROWS and (code,day)!=(ROWS[article][0],ROWS[article][2]):raise ValueError('Wrong target')
        idx=events.index[events.instrument_id.eq(instrument)&events.trade_date.eq(day)]
        if len(idx)!=1 or events.loc[idx[0],'status']!=MISSING:raise ValueError('Missing or already processed target')
        path=packet/d['original'];src=dict(instrument_id=instrument,trade_date=day,article='CNI'+article,
            source_original_path=str(path),source_text_path=str(path.with_suffix('.txt')),source_original_sha256=digest(path),
            source_text_sha256=digest(path.with_suffix('.txt')),source_manifest_sha256=digest(packet/'manifest.json'))
        keys.append((instrument,day))
        if article=='59493312':
            prior=prior_only(facts[article],facts['59648692'])
            if day!=prior['target_resumption'] or sources['59648692']['target']!=day:raise ValueError('Wrong prior-event relationship')
            prior.update(prior_source_url=d['url'],prior_source_sha256=d['sha256'],resumption_source_url=sources['59648692']['url'],
                         resumption_source_sha256=sources['59648692']['sha256'])
            events.loc[idx,'holder_prior_dated_share_allocation_json']=json.dumps(prior,ensure_ascii=False)
            plans.append(dict(src,status=MISSING,previous_action_excluded_json=json.dumps(prior,ensure_ascii=False),
                              source_limitation='June share transfer precedes July resumption; no target-day stock or cash determination'))
            continue
        total,parts=parse_direct(article,facts[article]);ratio=str(Decimal(total)/10)
        record=ROWS[article][1];scope='登记日在册无限售流通股股东' if article=='58151419' else '登记日在册流通股股东'
        detail=json.dumps(parts,ensure_ascii=False)
        updates=dict(status=STOCK,unambiguous_actual_bonus=ratio,holder_ratio_per_existing_share=ratio,
            holder_total_shares_per_10=total,holder_record_date=record,holder_new_shares_list_date=day,
            holder_scope=scope,holder_scheme_grammar='issuer_scoped_direct_stock_components',
            holder_source_article_codes='CNI'+article,holder_source_original_sha256=d['sha256'],
            holder_source_text_sha256=src['source_text_sha256'],holder_share_components_json=detail,
            holder_other_rights_and_nonshare_terms_json=json.dumps([NOTES[article]],ensure_ascii=False),
            holder_capital_reserve_shares_per_10=next(leg['shares_per_ten'] for leg in parts if leg['classification']=='capital_reserve'),
            full_historical_wealth_certified='False',account_level_rounding_certified='False')
        for col,val in updates.items():
            events.loc[idx,col]=val
            if col+'.1' in events:events.loc[idx,col+'.1']=val
        literals=frames['literal_actual_holder_terms']
        prev=literals.loc[literals.instrument_id.eq(instrument)&literals.trade_date.eq(day),'previous_date'].unique()
        if len(prev)!=1 or not prev[0]<=record<day:raise ValueError('Missing prior-date anchor in base')
        term=dict(instrument_id=instrument,trade_date=day,previous_date=prev[0],article_code='CNI'+article,
            notice_date=d['notice_date'],pdf_url=d['url'],pdf_sha256=d['sha256'],text_sha256=src['source_text_sha256'],
            actual_floating_bonus=ratio,share_ratio_ambiguous='False',effective_dates=day,literal_share_terms_json=json.dumps([
            dict(bonus=float(ratio),printed_per_ten=total,printed_decimal_places=3 if article=='18264533' else 0,
                 component_aggregation=True)],ensure_ascii=False),original_holder_stock_exclusions_json='[]',
            actual_holder_cash_verified='False',cash_receipt_date_verified='False',share_delivery_date_verified='False',
            contemporaneous_download_receipt_proved='False',may_use_as_order_time_evidence='False',full_physical_account_admission='False',
            company_total_capital_is_not_holder_entitlement='True',holder_scope=scope,holder_scheme_grammar=updates['holder_scheme_grammar'],
            source_pdf_path=str(path),source_text_path=src['source_text_path'],holder_share_components_json=detail,
            holder_other_rights_and_nonshare_terms_json=updates['holder_other_rights_and_nonshare_terms_json'])
        for col in list(term):
            if col+'.1' in literals:term[col+'.1']=term[col]
        terms.append(term);plans.append(dict(src,status=STOCK,direct_new_shares_per_old_share=ratio,direct_share_components_json=detail,
            separate_nonshare_terms_json=updates['holder_other_rights_and_nonshare_terms_json'],holder_scope=scope,
            stock_record_date=record,share_listing_date=day,ex_date='2010-07-15' if article=='58151419' else ''))
    others=~pd.MultiIndex.from_frame(old[['instrument_id','trade_date']]).isin(keys)
    pd.testing.assert_frame_equal(old.loc[others],events.loc[others,old.columns])
    for name,frame in [('event_decisions',events),('literal_actual_holder_terms',append_fields(frames['literal_actual_holder_terms'],terms)),
                       ('source_plan_terms',append_fields(frames['source_plan_terms'],plans))]:
        output.mkdir(exist_ok=True);hdr=headers[name]
        frame.to_csv(output/(name+'.csv'),index=False,header=hdr+list(frame.columns[len(hdr):]))
    summary=dict(events=len(events),changed_keys=keys,direct_share_cases=6,separate_prior_share_actions=1,
        base_version=base.name,base_manifest_sha256=digest(base/'manifest.json'),source_manifest_sha256=digest(packet/'manifest.json'),
        current_event_status_counts=events.status.value_counts().to_dict(),cash_receipt_proven=False,full_historical_wealth_certified=False,
        physical_account_admission=False,new_fits=0,new_backtests=0,strategy_test_state='SEALED')
    write(output/'summary.json',summary);(output/'source_code').mkdir()
    for f in [Path(__file__),Path(__file__).with_name('overlay_legacy_implementation_terms.py')]:
        (output/'source_code'/f.name).write_bytes(f.read_bytes())
    write(output/'manifest.json',dict(files={str(f.relative_to(output)):digest(f) for f in output.rglob('*') if f.is_file()}));validate_files(output)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for x in ['base','packet','output']:p.add_argument('--'+x,type=Path,required=True)
    print(json.dumps(run(**vars(p.parse_args())),ensure_ascii=False))
