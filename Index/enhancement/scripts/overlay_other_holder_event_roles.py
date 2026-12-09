"""Admit scoped direct stock from issuer originals and attach separately dated holder events."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import subprocess

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest
from overlay_legacy_implementation_terms import MISSING, STOCK, append_fields, norm

DIRECT={
 'sh.600691':('2015-07-08','2015-07-09','2015-07-10','3.2','除阳煤集团外的公司其他股东','2015年7月10日'),
 'sz.000536':('2014-09-24','2014-09-25','2014-09-25','4.5','除华映百慕大及华映纳闽之外的全体股东','2014年9月25日'),
 'sh.600755':('2006-07-06','2006-07-10','2006-07-10','4.5','流通股股东','七月十日'),
}
STRUCTURED={
 'sz.000887':dict(event_date='2007-03-30',registered='2007-03-29',type='proportional_stock_reduction',shares_retained_per_ten='3.2665',shares_cancelled_per_ten='6.7335'),
 'sh.600094':dict(type='suspension_period_reduction_then_separate_private_issuance',ordinary_shares_retained_fraction='0.57',stock_reduction_fraction='0.25',subsequent_surrender_fraction='0.24',additional_private_shares='1039471959',private_registration_completed='2011-06-21',private_issue_recipients=4),
 'sh.601088':dict(type='earlier_cash_distribution',record='2017-07-07',ex='2017-07-10',scheduled_payment='2017-07-10',gross_CNY_per_share='2.970',ordinary_component='0.460',special_component='2.510'),
 'sh.600755':dict(type='earlier_cash_distribution',record='2006-06-21',ex='2006-06-22',scheduled_payment='2006-06-28',gross_CNY_per_share='0.10',separate_company_capital_injection_CNY='30000000'),
 'sz.000156':dict(type='prior_private_issuance',registration='2012-08-29',named_asset_seller_count=5,new_private_shares='978090000'),
 'sz.000722':dict(type='prior_private_issuance',registration='2010-12-24',named_asset_seller_count=1,new_private_shares='196027546'),
 'sz.000981':dict(type='prior_reform_and_separate_private_issue',register='2011-05-27',issuer_reported_holder_class_credit_date='2011-05-30',shares_per_ten_eligible_old_float='3',payer_per_ten='1.35',separate_new_private_shares='698005200'),
 'sz.000616':dict(type='paid_public_issue_with_priority_subscription',total_issue_shares='59150000',original_unrestricted_priority_shares_subscribed='4211991',original_restricted_priority_shares_subscribed='0',eligible_old_holders_automatically_subscribed=False),
 'sz.000898':dict(type='paid_rights_subscription',record='2007-10-09',offered_per_ten='2.2',subscription_price_CNY='15.40',actual_subscribed='1106022150'),
 'sz.000982':dict(type='paid_rights_subscription',record='2012-08-27',offered_per_ten='3',subscription_price_CNY='3.89',actual_subscribed='162851205'),
 'sz.002312':dict(type='paid_rights_subscription',record='2014-10-14',offered_per_ten='2',subscription_price_CNY='10.14',actual_subscribed='72440237',cancelled_result_not_used=True),
}


def read_receipt(doc):
    file=Path(doc['source_path'])
    text=Path(doc.get('text_path',file.with_suffix('.txt')))
    if digest(file)!=doc['source_sha256'] or digest(text)!=doc['text_sha256']:
        raise ValueError('Issuer original or extracted text changed')
    if file.read_bytes().startswith(b'%PDF'):
        return norm(subprocess.check_output(['pdftotext','-layout',file,'-']).decode())
    return norm(text.read_text())


def check_role(r,text):
    code=r['instrument_id']
    if code[3:] not in text[:1800] or norm(r['literal_source_clause']) not in text:
        raise ValueError('Issuer code or selected source clause missing')
    if code in DIRECT:
        record,target,listing,rate,scope,listing_text=DIRECT[code]
        if target!=r['target'] or rate!=r['direct_positive_per_ten'] or norm(scope) not in text or listing_text not in text:
            raise ValueError('Wrong eligible holder, direct ratio or target')
    elif r['direct_positive_per_ten']!='' or code not in STRUCTURED:
        raise ValueError('Unexpected share amount for separately scoped event')


def check_related_sources(code,texts):
    clauses={
        'sh.600094':['缩股(比例为25%)和让渡(比例为24%)','股份数缩减至原来的57%','1,039,471,959股'],
        'sz.000887':['每10股将减少为3.2665股','全体股东每10股减6.7335股'],
        'sh.600755':['每股派发现金红利0.10元','3000万元货币资金'],
        'sh.601088':['合计派发现金股息每股人民币2.970元','现金每股人民币0.460元','现金每股人民币2.510元','2017/7/10'],
        'sz.000156':['978,090,000','2012年8月29日','千禧龙、二轻集团、东方星空及浙江发展'],
        'sz.000722':['2010年12月24日','196,027,546股'],
        'sz.000981':['流通股股东每10股获得3股对价','每10股送1.35股','2011年5月30日','698,005,200股'],
        'sz.000616':['5,915万股','优先配售股数:4,211,991股','优先配售股数:0股'],
        'sz.000898':['每10股配2.2股','15.40元/股','1,106,022,150'],
        'sz.000982':['每10股配3股','3.89元/股','162,851,205'],
        'sz.002312':['每10股配售2股','10.14元/股','72,440,237'],
    }
    if any(not any(clause in text for text in texts) for clause in clauses.get(code,[])):
        raise ValueError(f'Incomplete issuer scope, holder class or distribution terms for {code}')


def run(base,packet,history,output):
    if output.exists():raise ValueError('Use a fresh output')
    for root in [base,packet]:validate_files(root)
    inventory=pd.read_csv(packet/'event_roles.csv',dtype=str,keep_default_na=False)
    if (len(inventory)!=13 or inventory.instrument_id.duplicated().any()
            or set(inventory.instrument_id)!=(set(DIRECT)|set(STRUCTURED))):
        raise ValueError('Unexpected scope of holder audit')
    receipts={str(i['article']):i for i in json.loads((packet/'document_receipts.json').read_text())}
    tables={};headers={}
    for name in ['event_decisions','literal_actual_holder_terms','source_plan_terms']:
        path=base/(name+'.csv');tables[name]=pd.read_csv(path,dtype=str,keep_default_na=False)
        with path.open(encoding='utf-8-sig') as f:headers[name]=next(csv.reader(f))
    old=tables['event_decisions']
    if len(old)!=189 or old.duplicated(['instrument_id','trade_date']).any():
        raise ValueError('Expected the unchanged 189-key primary cohort')
    events=old.copy();plans=[];terms=[];changed=[]
    for r in inventory.to_dict('records'):
        code=r['instrument_id'];day=r['target'];ids=r['source_ids'].split(',')
        doc=receipts[ids[0]];texts=[read_receipt(receipts[i]) for i in ids]
        check_role(r,texts[0])
        check_related_sources(code,texts)
        idx=events.index[events.instrument_id.eq(code)&events.trade_date.eq(day)]
        if len(idx)!=1 or events.loc[idx[0],'status']!=MISSING:raise ValueError('Missing or already adjudicated base event')
        changed.append((code,day));extra=STRUCTURED.get(code,{})
        if extra:
            role=dict(extra,individual_credit_or_election_certified=False,universal_zero_allocation_inferred=False)
            events.loc[idx,'holder_separate_event_roles_json']=json.dumps(role,ensure_ascii=False)
        plan=dict(instrument_id=code,trade_date=day,article=ids[0],source_original_sha256=doc['source_sha256'],
            source_text_sha256=doc['text_sha256'],source_original_path=doc['source_path'],source_text_path=doc['text_path'],
            source_manifest_sha256=digest(packet/'manifest.json'),source_limitation=r['source_note'],
            source_receipts_json=json.dumps([receipts[i] for i in ids],ensure_ascii=False),status=MISSING,
            separate_event_roles_json=json.dumps(extra,ensure_ascii=False))
        if code in DIRECT:
            record,target,listing,per,scope,_=DIRECT[code];ratio=str(Decimal(per)/10)
            dates=pd.read_parquet(history,columns=['trade_date'],filters=[('instrument_id','=',code),('observed_trade','=',True),
                    ('trade_date','<',pd.Timestamp(target)),('trade_date','>=',pd.Timestamp(target)-pd.Timedelta(days=1000))])
            prev=dates.trade_date.max().strftime('%Y-%m-%d')
            if not prev<=record<target:raise ValueError('Stock record date outside connection')
            updates=dict(status=STOCK,unambiguous_actual_bonus=ratio,documents=str(int(events.loc[idx[0],'documents'])+1),
                holder_ratio_per_existing_share=ratio,holder_total_shares_per_10=per,holder_capital_reserve_shares_per_10=per,
                holder_record_date=record,holder_new_shares_list_date=listing,holder_source_article_codes=ids[0],
                holder_source_original_sha256=doc['source_sha256'],holder_source_text_sha256=doc['text_sha256'],holder_scope=scope,
                holder_scheme_grammar='capital_reserve_to_explicitly_eligible_holder_class',full_historical_wealth_certified='False',
                account_level_rounding_certified='False')
            for k,v in updates.items():
                events.loc[idx,k]=v
                if k+'.1' in events:events.loc[idx,k+'.1']=v
            term=dict(instrument_id=code,trade_date=day,previous_date=prev,article_code=ids[0],notice_date=doc['notice_date'],
                pdf_url=doc['url'],pdf_sha256=doc['source_sha256'],text_sha256=doc['text_sha256'],actual_floating_bonus=ratio,
                literal_share_terms_json=json.dumps([dict(bonus=float(ratio),printed_per_ten=per,printed_decimal_places=1)]),
                original_holder_stock_exclusions_json='[]',actual_holder_cash_verified='False',cash_receipt_date_verified='False',
                share_delivery_date_verified='False',contemporaneous_download_receipt_proved='False',may_use_as_order_time_evidence='False',
                full_physical_account_admission='False',company_total_capital_is_not_holder_entitlement='True',holder_scope=scope,
                source_pdf_path=doc['source_path'],source_text_path=doc['text_path'],effective_dates=day)
            for k in list(term):
                if k+'.1' in tables['literal_actual_holder_terms']:term[k+'.1']=term[k]
            terms.append(term)
            plan.update(status=STOCK,direct_new_shares_per_old_share=ratio,stock_record_date=record,share_listing_date=listing,holder_scope=scope)
        plans.append(plan)
    others=~pd.MultiIndex.from_frame(old[['instrument_id','trade_date']]).isin(changed)
    pd.testing.assert_frame_equal(old.loc[others],events.loc[others,old.columns])
    output.mkdir()
    for name,frame in [('event_decisions',events),('literal_actual_holder_terms',append_fields(tables['literal_actual_holder_terms'],terms)),
                       ('source_plan_terms',append_fields(tables['source_plan_terms'],plans))]:
        hdr=headers[name];frame.to_csv(output/(name+'.csv'),index=False,header=hdr+list(frame.columns[len(hdr):]))
    for auxiliary in ['dated_entitlement_events.csv','issuer_exclusion_receipts.csv']:
        if (base/auxiliary).is_file():
            (output/auxiliary).write_bytes((base/auxiliary).read_bytes())
    summary=dict(events=len(events),changed_keys=changed,direct_stock_cases=len(terms),base_version=base.name,
        base_manifest_sha256=digest(base/'manifest.json'),source_manifest_sha256=digest(packet/'manifest.json'),
        current_event_status_counts=events.status.value_counts().to_dict(),physical_account_admission=False,
        full_historical_wealth_certified=False,new_fits=0,new_backtests=0,strategy_test_state='SEALED')
    write(output/'summary.json',summary);(output/'source_code').mkdir()
    for script in [Path(__file__),Path(__file__).with_name('overlay_legacy_implementation_terms.py')]:
        (output/'source_code'/script.name).write_bytes(script.read_bytes())
    write(output/'manifest.json',dict(files={str(f.relative_to(output)):digest(f) for f in output.rglob('*') if f.is_file()}));validate_files(output)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','packet','history','output']:p.add_argument('--'+k,type=Path,required=True)
    print(json.dumps(run(**vars(p.parse_args())),ensure_ascii=False))
