#!/usr/bin/env python3
"""Append three directly supported holder-term cases to v12; never rewrite v12."""
import argparse, csv, hashlib, json, re
from pathlib import Path
from decimal import Decimal

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'enhancement/data'
BASE=DATA/'actual-holder-entitlement-audit-20261209-v12'
OUT=DATA/'actual-holder-entitlement-audit-20261209-v13'
CONN=DATA/'remaining-connection-sources-20261208-v1'
CNINFO=DATA/'remaining-cninfo-proofs-20261208-v3'
LEGACY=DATA/'remaining-legacy-cninfo-originals-20261208-v1'
CASES=[
 {'id':'sh.600095','date':'2006-07-28','article':'AN201202260003932618','secondary':'CNI17786545','grammar':'reform_float_holder_capital_reserve_stock','scope':'方案实施股权登记日登记在册的全体流通股股东','required':['流通股股东每持有10股流通股将获得由公司','资本公积金定向转增的6.6股股份'],'record':'2006-07-26','effective':'2006-07-28','stock_list':'2006-07-28'},
 {'id':'sh.600248','date':'2007-02-15','article':'AN201202270004184125','grammar':'reform_float_holder_stock_plus_nonshare_lease_term','scope':'方案实施股权登记日登记在册的全体流通股股东','required':['流通股股东每持有 10 股流通股','将获得定向转增的 2.6838','6000 万元租赁经营收益'],'record':'2007-02-13','effective':'2007-02-15','stock_list':'2007-02-15'},
 {'id':'sz.000680','date':'2006-05-29','article':'CNI17164984','grammar':'reform_paid_stock_plus_capital_reserve_plus_gross_cash','scope':'2006年5月26日股份变更登记日在册的全体流通股股东','required':['流通股股东每 10 股获得非流通股支付的 1 股股份','获得公司公积金转增的 1 股股份','流通股股东实际现金所得为每 10 股获得现金 1.76 元'],'record':'2006-05-26','effective':'2006-05-29','stock_list':'2006-05-29'},
]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f); rows=list(r); fields=list(r.fieldnames or [])
 return rows,fields
def writecsv(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def append_missing_fields(fields, additions):
 # v12 already owns the seven holder cash/scope columns. Re-appending them
 # creates repeated CSV headers, which later readers mangle as ``.1``.
 return fields + [name for name in additions if name not in fields]
def source(article):
 roots=[CONN,CNINFO,LEGACY]
 for root in roots:
  text=root/'text'/f'{article}.txt'
  binary_candidates=[root/'pdf'/f'{article}.pdf',root/'original'/f'{article}.bin']
  binary=next((p for p in binary_candidates if p.exists()),None)
  if text.exists() and binary:return text,binary
 raise FileNotFoundError(article)
def parse(text,case):
 text=re.sub(r'\s+','',text)
 for term in case['required']:
  if re.sub(r'\s+','',term) not in text:raise ValueError(f"{case['article']}: required source term missing: {term}")
 if case['id']=='sh.600095':
  m=re.search(r'每(?:持有)?10股(?:流通股)?(?:将)?获得(?:由公司)?资本公积金定向转增的?([\d.]+)股',text)
  # Original says 6.6 new shares per ten. Reference price is an independent
  # quoted field and is deliberately parsed separately.
  m2=re.search(r'权参考价\s*([\d.]+)\s*元',text)
  if not m or not m2:raise ValueError('600095 holder stock or official reference quote not explicit')
  stock=Decimal(m[1])/Decimal(10)
  return {'stock':stock,'cash':Decimal(0),'quote_reference':m2.group(1),'legs':[{'kind':'capital_reserve_transfer','shares_per_ten':m[1]}], 'note':'2.93元为公告除权参考价字段，不是流通股股东现金或新股数量。'}
 if case['id']=='sh.600248':
  m=re.search(r'流通股股东每持有10股流通股将获得定向转增的([\d.]+)股',text)
  lease=re.search(r'合计取得\s*([\d.]+)\s*万元租赁经营收益',text)
  equivalent=re.search(r'相当于流通股股东每\s*10\s*股获得\s*([\d.]+)\s*股的对价',text)
  if not (m and lease and equivalent):raise ValueError('600248 share leg and separately scoped lease term are not all present')
  return {'stock':Decimal(m[1])/Decimal(10),'cash':Decimal(0),'quote_reference':'','legs':[{'kind':'capital_reserve_transfer','shares_per_ten':m[1]}], 'note':f"separate lease-income commitment {lease[1]}万元; source-equivalent {equivalent[1]} shares/10 is not additional stock or proven account cash"}
 # 000680 has two direct stock legs and a gross cash amount. Require both
 # wording units before summing the two literal, different share sources.
 stock_legs=[]
 for phrase in [r'每10股获得非流通股支付的(1)股股份',r'每10股获得(1)股转增的股份']:
  m=re.search(phrase,text)
  if m:stock_legs.append(m[1])
 cash=re.search(r'流通股股东实际现金所得为每\s*10\s*股获得现金\s*([\d.]+)\s*元（含税',text)
 if len(stock_legs)<2 or not cash:raise ValueError('000680 needs both distinct one-share legs and gross-cash wording')
 return {'stock':sum(map(Decimal,stock_legs))/Decimal(10),'cash':Decimal(cash[1])/Decimal(10),'quote_reference':'','legs':[{'kind':'nonfloating_holder_consideration','shares_per_ten':1},{'kind':'capital_reserve_transfer','shares_per_ten':1}], 'note':'gross declared cash receivable; receipt not proven'}

def run(output=OUT,base=BASE):
 if output.exists():raise FileExistsError(output)
 events,ef=readcsv(base/'event_decisions.csv');terms,tf=readcsv(base/'literal_actual_holder_terms.csv')
 em={(r['instrument_id'],r['trade_date']):r for r in events}; tk={(r['instrument_id'],r['trade_date']) for r in terms}
 if len(events)!=189 or len(terms)!=232:raise ValueError('unexpected v12 base schema/count')
 audit=[]
 for c in CASES:
  key=(c['id'],c['date']);e=em.get(key)
  prior_term=next((r for r in terms if (r.get('instrument_id'),r.get('trade_date'))==key),None)
  if not e:raise ValueError(f'base target mismatch {key}')
  if c['id']=='sh.600095':
   if e['status']!='UNAMBIGUOUS_FLOATING_SHARE_RATIO' or e['unambiguous_actual_bonus']!='0.66' or prior_term is None:raise ValueError('600095 v12 share term/quote conflict baseline changed')
  elif e['status']!='CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS':raise ValueError(f'base target mismatch {key}')
  textpath,binary=source(c['article']);txt=textpath.read_text(encoding='utf-8',errors='replace'); parsed=parse(txt,c)
  textsha,binarysha=sha(textpath),sha(binary)
  second=[]
  if c.get('secondary'):
   st,sb=source(c['secondary']);stext=st.read_text(encoding='utf-8',errors='replace');sp=parse(stext,c)
   if parsed['stock']!=sp['stock'] or parsed['cash']!=sp['cash'] or parsed.get('quote_reference')!=sp.get('quote_reference'):raise ValueError(f"secondary source conflict: {c['secondary']}")
   second=[{'article':c['secondary'],'text_sha256':sha(st),'original_sha256':sha(sb)}]
  if key in tk and c['id']!='sh.600095':raise ValueError(f'duplicate term row {key}')
  stock=str(parsed['stock']);cash=str(parsed['cash']); status='UNAMBIGUOUS_FLOATING_SHARE_RATIO' if parsed['stock'] else 'EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION'
  capital_leg=sum(Decimal(str(x['shares_per_ten'])) for x in parsed['legs'] if x['kind']=='capital_reserve_transfer')
  other_leg=sum(Decimal(str(x['shares_per_ten'])) for x in parsed['legs'] if x['kind']=='nonfloating_holder_consideration')
  e.update(status=status,unambiguous_actual_bonus=stock,cash_and_delivery_terms_still_required='True',holder_ratio_per_existing_share=stock,holder_capital_reserve_shares_per_10=str(capital_leg),holder_surplus_reserve_shares_per_10='0',holder_total_shares_per_10=str(parsed['stock']*10),holder_record_date=c['record'],holder_credit_date=c['effective'],holder_new_shares_list_date=c['stock_list'],holder_source_article_codes=';'.join([c['article']]+[x['article'] for x in second]),holder_source_original_sha256=binarysha,holder_source_text_sha256=textsha,
    holder_explicit_gross_cash_receivable_per_share=cash,holder_cash_currency='CNY',holder_cash_status='DECLARED_RECEIVABLE_ONLY',holder_cash_payment_date=c['effective'] if parsed['cash'] else '',holder_scope=c['scope'],holder_scheme_grammar=c['grammar'],holder_dates_scope='issuer terms; no account-level receipt proof',holder_other_consideration_shares_per_10=str(other_leg),issuer_official_reference_price_separate_from_holder_entitlement=parsed['quote_reference'],full_historical_wealth_certified='False',account_level_rounding_certified='False')
  per_ten=format(parsed['stock']*10,'f'); printed_dp=len(per_ten.split('.')[1]) if '.' in per_ten else 0
  legacy_terms=[{'bonus':float(parsed['stock']),'method':'literal_actual_holder_share_ratio','snippet':' | '.join(c['required']),'printed_per_ten':per_ten,'printed_decimal_places':printed_dp,'approximate_phrase':False,'company_total_capital_is_not_holder_bonus':True}]
  literal={'instrument_id':c['id'],'trade_date':c['date'],'effective_dates':json.dumps({'record_date':c['record'],'ex_date':c['effective'],'cash_payment_date':c['effective'] if parsed['cash'] else None,'share_listing_date':c['stock_list']},sort_keys=True),'article_code':c['article'],'pdf_sha256':binarysha,'text_sha256':textsha,'actual_floating_bonus':stock,'share_ratio_ambiguous':'False','whole_document_unambiguous_bonus':'True','whole_document_share_ratio_ambiguous':'False','current_plan_summary_json':json.dumps({'scope':c['scope'],'grammar':c['grammar'],'stock_per_old_share':str(parsed['stock']),'gross_cash_receivable_per_old_share':str(parsed['cash']),'share_legs':parsed['legs'],'additional_scope_note':parsed['note'],'quote_reference':parsed['quote_reference'],'quote_reference_is_holder_consideration':False,'supplemental_sources':second},ensure_ascii=False,sort_keys=True),'literal_share_terms_json':json.dumps(legacy_terms,ensure_ascii=False,sort_keys=True),'original_holder_stock_exclusions_json':json.dumps({'holder_scope':c['scope'],'excluded_nonholder_benefit_or_quote_note':parsed['note']},ensure_ascii=False,sort_keys=True),'actual_holder_cash_verified':'False','cash_receipt_date_verified':'False','share_delivery_date_verified':'False','contemporaneous_download_receipt_proved':'False','may_use_as_order_time_evidence':'False','company_total_capital_is_not_holder_entitlement':'True','full_physical_account_admission':'False','source_text_path':str(textpath.relative_to(ROOT)),'source_pdf_path':str(binary.relative_to(ROOT)),'holder_scope':c['scope'],'holder_scheme_grammar':c['grammar'],'explicit_gross_cash_receivable_per_share':cash,'cash_status':'DECLARED_RECEIVABLE_ONLY','source_phrases':json.dumps(c['required'],ensure_ascii=False)}
  if prior_term:
   prior_quote=prior_term.get('provider_reference','')
   literal['provider_reference']=prior_quote
   literal['current_plan_summary_json']=json.dumps({'scope':c['scope'],'grammar':c['grammar'],'stock_per_old_share':str(parsed['stock']),'gross_cash_receivable_per_old_share':str(parsed['cash']),'share_legs':parsed['legs'],'additional_scope_note':parsed['note'],'issuer_official_quote_reference':parsed['quote_reference'],'previous_provider_reference_preserved':prior_quote,'quote_conflict_retained':str(bool(prior_quote and prior_quote!=parsed['quote_reference'])),'quote_reference_is_holder_consideration':False,'supplemental_sources':second},ensure_ascii=False,sort_keys=True)
   prior_term.update(literal)
  else:terms.append(literal)
  audit.append({'instrument_id':c['id'],'trade_date':c['date'],'article':c['article'],'source_text_sha256':textsha,'source_original_sha256':binarysha,'source_text_path':str(textpath.relative_to(ROOT)),'source_original_path':str(binary.relative_to(ROOT)),'holder_scope':c['scope'],'scheme_grammar':c['grammar'],'stock_per_old_share':parsed['stock'],'gross_cash_cny_per_old_share':parsed['cash'],'record_date':c['record'],'ex_date':c['effective'],'share_list_date':c['stock_list'],'official_quote_reference':parsed['quote_reference'],'previous_provider_reference_preserved':prior_term.get('provider_reference','') if prior_term else '','quote_conflict_retained':str(bool(prior_term and prior_term.get('provider_reference') and prior_term.get('provider_reference')!=parsed['quote_reference'])),'reference_quote_is_holder_consideration':'False','source_note':parsed['note'],'secondary_sources_json':json.dumps(second,ensure_ascii=False)})
 ef=append_missing_fields(ef,['holder_explicit_gross_cash_receivable_per_share','holder_cash_currency','holder_cash_status','holder_cash_payment_date','holder_scope','holder_scheme_grammar','holder_dates_scope','holder_other_consideration_shares_per_10','issuer_official_reference_price_separate_from_holder_entitlement'])
 tf=append_missing_fields(tf,['source_text_path','source_pdf_path','holder_scope','holder_scheme_grammar','explicit_gross_cash_receivable_per_share','cash_status','source_phrases'])
 output.mkdir(parents=True)
 writecsv(output/'event_decisions.csv',events,ef);writecsv(output/'literal_actual_holder_terms.csv',terms,tf)
 writecsv(output/'source_plan_terms.csv',audit,list(audit[0]))
 summary={'schema':'actual_holder_entitlement_overlay_v13_v8_compatible','base_version':'actual-holder-entitlement-audit-20261209-v12','base_manifest_sha256':sha(base/'manifest.json'),'events':len(events),'literal_holder_term_rows':len(terms),'changed_keys':[{'instrument_id':c['id'],'trade_date':c['date']} for c in CASES],'new_cases':2,'600095_enriched_existing_case':True,'status_counts':{s:sum(r['status']==s for r in events) for s in sorted({r['status'] for r in events})},'cash_means_receivable_only':True,'full_historical_wealth_certified':False,'physical_account_admission':False,'quote_reference_is_holder_consideration':False,'source_hashes':{a:{'text_sha256':x['source_text_sha256'],'original_sha256':x['source_original_sha256']} for a,x in zip([c['article'] for c in CASES],audit)}}
 (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (output/'summary_v12.json').write_bytes((base/'summary.json').read_bytes())
 manifest={'files':{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}}
 (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
 return summary

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=BASE);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();print(json.dumps(run(a.output,a.base),ensure_ascii=False,indent=2))
