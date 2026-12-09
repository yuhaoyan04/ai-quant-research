#!/usr/bin/env python3
"""Retype 600095 issuer and exchange reference values without changing v13."""
import argparse,csv,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'enhancement/data'
BASE=DATA/'actual-holder-entitlement-audit-20261209-v13'
OUT=DATA/'actual-holder-entitlement-audit-20261209-v14'
DAILY=DATA/'pre2025-sse-daily-archive-reference-certificates-20261209-v1'
DAILY_FILE=DAILY/'original/600095_2006-07-28.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);return list(r),list(r.fieldnames or [])
def csvwrite(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def run(out=OUT,base=BASE):
 if out.exists():raise FileExistsError(out)
 manifest=json.loads((DAILY/'manifest.json').read_text())['files']
 rel=str(DAILY_FILE.relative_to(DAILY))
 if manifest.get(rel)!=sha(DAILY_FILE):raise ValueError('SSE daily original hash is not bound by its archive manifest')
 response=json.loads(DAILY_FILE.read_text(encoding='utf-8'))
 row=next((r for r in response.get('result',[]) if r.get('id')=='600095' and r.get('closeTxDate')=='2006-07-28'),None)
 if not row:raise ValueError('official SSE daily response lacks exact target row')
 exchange=row.get('last_close_price'); closing=row.get('closePrice')
 if exchange!=3.52 or closing!=3.19:raise ValueError('unexpected official daily value; re-review before retagging')
 events,ef=csvread(base/'event_decisions.csv');terms,tf=csvread(base/'literal_actual_holder_terms.csv');plan,pf=csvread(base/'source_plan_terms.csv')
 key=('sh.600095','2006-07-28')
 e=next(r for r in events if (r['instrument_id'],r['trade_date'])==key)
 t=next(r for r in terms if (r['instrument_id'],r['trade_date'])==key)
 p=next(r for r in plan if (r['instrument_id'],r['trade_date'])==key)
 if e['unambiguous_actual_bonus']!='0.66' or p.get('official_quote_reference')!='2.93':raise ValueError('v13 holder or issuer-announced term changed')
 # The old provider field remains as archived. It is not relabeled; the new
 # exchange value is admitted only from this bound SSE daily response.
 provider=t.get('provider_reference','')
 if provider!='3.52':raise ValueError('v13 provider-reference baseline changed')
 p['issuer_announced_reference']='2.93'
 p['exchange_traded_reference']=str(exchange)
 p['exchange_daily_last_close_price']=str(exchange)
 p['exchange_daily_close_price']=str(closing)
 p['legacy_v13_provider_reference_preserved']=provider
 p['official_daily_file_sha256']=sha(DAILY_FILE)
 p['official_daily_manifest_sha256']=sha(DAILY/'manifest.json')
 p['issuer_reference_and_last_close_are_distinct_fields']='True'
 p['gross_cash_cny_per_old_share']=''
 p['cash_term_status']='NO_CASH_RECEIVABLE_STATED_IN_IMPLEMENTATION_NOTICE'
 # Never infer that the holder received cash. The v13 amount 0 was an
 # unsupported absence-to-zero conversion, so clear it in this successor.
 p['source_note']=p.get('source_note','')+'; explicit announcement itemized a 6.6-per-10 share leg; no cash receivable value inferred.'
 e['issuer_announced_reference']='2.93';e['exchange_traded_reference']=str(exchange)
 e.pop('issuer_official_reference_price_separate_from_holder_entitlement',None)
 e['holder_explicit_gross_cash_receivable_per_share']='';e['holder_cash_status']='NO_CASH_RECEIVABLE_STATED_IN_IMPLEMENTATION_NOTICE';e['holder_cash_payment_date']=''
 t['explicit_gross_cash_receivable_per_share']='';t['cash_status']='NO_CASH_RECEIVABLE_STATED_IN_IMPLEMENTATION_NOTICE'
 plan_summary=json.loads(t['current_plan_summary_json'])
 plan_summary.pop('issuer_official_quote_reference',None);plan_summary.pop('previous_provider_reference_preserved',None);plan_summary.pop('quote_conflict_retained',None)
 plan_summary.update({'issuer_announced_reference':2.93,'exchange_traded_reference':exchange,'exchange_daily_last_close_price':exchange,'exchange_daily_close_price':closing,'legacy_v13_provider_reference_preserved':provider,'issuer_reference_and_last_close_are_distinct_fields':True,'cash_term_status':'NO_CASH_RECEIVABLE_STATED_IN_IMPLEMENTATION_NOTICE'})
 t['current_plan_summary_json']=json.dumps(plan_summary,ensure_ascii=False,sort_keys=True)
 t['issuer_announced_reference']='2.93';t['exchange_traded_reference']=str(exchange);t['exchange_daily_file_sha256']=sha(DAILY_FILE);t['legacy_v13_provider_reference_preserved']=provider
 summary=json.loads((base/'summary.json').read_text())
 summary.update({'schema':'actual_holder_entitlement_overlay_v14_v8_compatible','base_version':'actual-holder-entitlement-audit-20261209-v13','base_manifest_sha256':sha(base/'manifest.json'),'reference_field_rule':'issuer-announced reference price and exchange last close are distinct, separately sourced fields','600095_reference_fields':{'issuer_announced_reference':2.93,'exchange_traded_reference':exchange,'exchange_daily_last_close_price':exchange,'exchange_daily_close_price':closing,'legacy_provider_reference_preserved':provider,'sse_daily_file_sha256':sha(DAILY_FILE),'sse_daily_manifest_sha256':sha(DAILY/'manifest.json')},'cash_absence_policy':'absence of an explicit cash term remains blank; no receipt is inferred'})
 out.mkdir(parents=True)
 event_fields=[f for f in ef if f!='issuer_official_reference_price_separate_from_holder_entitlement']+['issuer_announced_reference','exchange_traded_reference']
 term_fields=tf+['issuer_announced_reference','exchange_traded_reference','exchange_daily_file_sha256','legacy_v13_provider_reference_preserved']
 csvwrite(out/'event_decisions.csv',events,event_fields)
 csvwrite(out/'literal_actual_holder_terms.csv',terms,term_fields)
 plan_fields=[f for f in pf if f not in ('official_quote_reference','previous_provider_reference_preserved','quote_conflict_retained')]+['issuer_announced_reference','exchange_traded_reference','exchange_daily_last_close_price','exchange_daily_close_price','legacy_v13_provider_reference_preserved','official_daily_file_sha256','official_daily_manifest_sha256','issuer_reference_and_last_close_are_distinct_fields','cash_term_status']
 csvwrite(out/'source_plan_terms.csv',plan,plan_fields)
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'summary_v13.json').write_bytes((base/'summary.json').read_bytes())
 (out/'sse_daily_binding.json').write_text(json.dumps({'instrument_id':'sh.600095','trade_date':'2006-07-28','status':'RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED','source_archive':'pre2025-sse-daily-archive-reference-certificates-20261209-v1','source_file':rel,'source_file_sha256':sha(DAILY_FILE),'source_manifest_sha256':sha(DAILY/'manifest.json'),'fields':{'last_close_price':exchange,'closePrice':closing,'closeTxDate':row['closeTxDate']},'issuer_announced_reference_from_holder_notice':2.93,'fields_are_not_interchangeable':True},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'manifest.json').write_text(json.dumps({'files':{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}},indent=2)+'\n',encoding='utf-8')
 return summary
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--base',type=Path,default=BASE);a.add_argument('--output',type=Path,default=OUT);x=a.parse_args();print(json.dumps(run(x.output,x.base),ensure_ascii=False,indent=2))
