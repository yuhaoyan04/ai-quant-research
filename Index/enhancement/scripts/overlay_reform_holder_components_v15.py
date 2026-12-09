#!/usr/bin/env python3
"""Add four issuer-notice based share-reform cases as typed stock components."""
import argparse,csv,hashlib,json,re
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'enhancement/data'
BASE=DATA/'actual-holder-entitlement-audit-20261209-v14'
OUT=DATA/'actual-holder-entitlement-audit-20261209-v15'
PACKET=DATA/'reform-beneficiary-check-20261209-source-v1'
CNINFO=DATA/'remaining-cninfo-proofs-20261208-v3'
CASES=[
 {'id':'sh.600656','date':'2008-07-01','file':'original/600656_20080624.txt','binary':'original/600656_20080624.pdf','pdf_ref':'CNI40743550','record':'2008-06-27','listing':'2008-07-01'},
 {'id':'sh.600785','date':'2006-09-01','file':'original/600785_20060830.txt','binary':'original/600785_20060830.pdf','pdf_ref':'CNI18174515','record':'2006-08-31','listing':'','prior_article':'CNI18085787'},
 {'id':'sh.600867','date':'2006-06-07','file':'original/600867_20060602.txt','binary':'original/600867_20060602.pdf','pdf_ref':'CNI17229731','record':'2006-06-05','listing':'2006-06-07'},
 {'id':'sh.600608','date':'2007-06-28','file':'original/600608_20070628.txt','binary':'original/600608_20070628.pdf','pdf_ref':'Eastmoney-hosted issuer notice mirror','record':'2007-06-25','listing':'2007-06-28'},
]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normalized(text):return re.sub(r'\s+','',text)
def parse(case,text,prior_text=None):
 s=normalized(text); code=case['id']
 if code=='sh.600656':
  allleg=re.search(r'全体股东每10股转增([\d.]+)股',s)
  floatleg=re.search(r'全体流通股股东每10股定向转增([\d.]+)股',s)
  floatbase=re.search(r'现有流通股(?:股)?本([\d,]+)股为基数',s)
  floatcount=re.search(r'流通股82,045,583.*?5,743,191',s)
  if not (allleg and floatleg) or '总体对价水平相当于流通股股东每10股获得不低于4.69股' not in s or '51%的股权无偿注入上市公司' not in s:
   raise ValueError('600656 requires both direct stock legs plus the separate nonshare promise clauses')
  if not floatbase or not floatcount or abs(Decimal(floatleg[1])-Decimal('5743191')/Decimal('82045583')*10)>Decimal('0.05'):
   raise ValueError('600656 directed share ratio does not reconcile to the issuer execution table within printed precision')
  return {'share':(Decimal(allleg[1])+Decimal(floatleg[1]))/10,'per_ten':Decimal(allleg[1])+Decimal(floatleg[1]),'record':case['record'],'listing':case['listing'],'cash':None,
    'components':[{'class':'capital_reserve_conversion_all_holders','shares_per_ten':allleg[1]},{'class':'additional_directed_capital_reserve_conversion_floating_holders','shares_per_ten':floatleg[1]}],
    'separate_nonshare_terms':['51% subsidiary equity injected into issuer','future profit commitment; cash makewhole is conditional and not confirmed paid'],'comparison_only':'aggregate overall consideration >=4.69 shares/10 includes nonshare components; excluded from direct share count'}
 if code=='sh.600785':
  prior=normalized(prior_text or '')
  priorleg=re.search(r'10:2的比例向全体股东转增股份',prior)
  prior_record=re.search(r'股权登记日：?(2006年8月25日)',prior)
  prior_ex=re.search(r'除权日：?(2006年8月28日)',prior)
  prior_credit=re.search(r'转增股份将于2006年8月28日直接计入股东帐户',prior)
  current_scope=re.search(r'物美商业向全体流通股股东每10股免费派送10份认沽权利',s)
  strike=re.search(r'行权价格为([\d.]+)元',s)
  exercise_record=re.search(r'(2007年5月29日)登记在册的全体无限售条件的流通股股东',s)
  exercise_date=re.search(r'认沽权利的行权日[，,]?即(2007年5月31日)',s)
  prior_listing=re.search(r'复牌日：2006年9月1日.*?本次资本公积金转增股份亦在该日上市流通',s)
  if not all([priorleg,prior_record,prior_ex,prior_credit,current_scope,strike,exercise_record,exercise_date,prior_listing]):
   raise ValueError('600785 must distinguish the August 28 transfer from September 1 reform/resumption rights')
  # The 2/10 conversion was already registered/ex-dividend/credited on Aug 28.
  # The Sep 1 resumption event provides put rights, not new shares.
  return {'share':Decimal(0),'per_ten':Decimal(0),'record':case['record'],'listing':'','cash':None,
    'components':[],'prior_share_action':{'shares_per_ten':'2','record_date':'2006-08-25','ex_date':'2006-08-28','credit_date':'2006-08-28','belongs_to_target_event':False},
    'separate_nonshare_terms':[{'class':'put_warrant','warrants_per_ten':'10','strike_cny':strike[1],'exercise_record_date':'2007-05-29','exercise_date':'2007-05-31','is_stock_or_cash_receipt':False}],
    'comparison_only':'the prior 2/10 conversion is not counted again on 2006-09-01'}
 if code=='sh.600867':
  paid=re.search(r'流通股股东每10股将获付(\d+)股公司股份',s)
  reserve=re.search(r'流通股股东每持有10股流通股将获得(\d+)股的转增股份',s)
  equiv=re.search(r'每10股将共计获付相当于([\d.]+)股的对价',s)
  paidcount=re.search(r'非流通股股东共支付([\d,]+)股公司股份',s)
  floatbase=re.search(r'现有流通股股本([\d,]+)股为基数',s)
  if not (paid and reserve and equiv and paidcount and floatbase):raise ValueError('600867 requires distinct holder stock legs, aggregate share count, base, and separately stated equivalent')
  if abs(Decimal(paid[1])-Decimal(paidcount[1].replace(',',''))/Decimal(floatbase[1].replace(',',''))*10)>Decimal('0.005'):
   raise ValueError('600867 transferred share count does not reconcile to the holder ratio')
  per=Decimal(paid[1])+Decimal(reserve[1])
  return {'share':per/10,'per_ten':per,'record':case['record'],'listing':case['listing'],'cash':None,
    'components':[{'class':'nonfloating_shareholder_stock_transfer','shares_per_ten':paid[1]},{'class':'capital_reserve_conversion_directed_to_floating_holders','shares_per_ten':reserve[1]}],
    'separate_nonshare_terms':[],'comparison_only':f"aggregate equivalent {equiv[1]} shares/10 is not the number of shares delivered"}
 # 600608: source directly states 4.65 delivered shares per ten, including
 # 4.5 conversion and the share transfer pool. Do not use payer-side 1.5/10.
 headline=re.search(r'流通股股东每持有10股流通股股票将获得([\d.]+)股股票',s)
 reserve=re.search(r'全体流通股股东每10股定向转增([\d.]+)股',s)
 transfer=re.search(r'共向流通股股东送出([\d,]+)股',s)
 floatbase=re.search(r'流通股169,638,021',s)
 payer=re.search(r'其它五家非流通股股东.*?每10股送出([\d.]+)股',s)
 equiv=re.search(r'相当于流通股股东每10股将共获付([\d.]+)股对价',s)
 if not all([headline,reserve,transfer,payer,equiv,floatbase]):raise ValueError('600608 must retain recipient total, reserve leg, recipient base/transfer pool, payer basis, and aggregate-equivalent distinction')
 total=Decimal(headline[1]);reserve_per=Decimal(reserve[1]);transfer_component=total-reserve_per
 share_count=Decimal(transfer[1].replace(',',''));base_count=Decimal('169638021')
 if abs(transfer_component-share_count/base_count*10)>Decimal('0.005'):raise ValueError('600608 recipient transfer pool does not reconcile to the rounded component ratio')
 return {'share':total/10,'per_ten':total,'record':case['record'],'listing':case['listing'],'cash':None,
    'components':[{'class':'nonfloating_shareholder_stock_transfer_recipient_side_aggregate_component','shares_per_ten':str(transfer_component),'source_total_shares':transfer[1].replace(',',''),'rounding':'announcement headline aggregate minus separately stated 4.5/10 transfer; not account-level allocation'}, {'class':'capital_reserve_conversion_directed_to_floating_holders','shares_per_ten':str(reserve_per)}],
    'payer_basis_shares_per_ten':payer[1], 'separate_nonshare_terms':[{'class':'asset_injection','value':'silver mine exploration right assessed at 84.85 million CNY','not_per_account_stock':True}],
    'comparison_only':f"overall equivalent {equiv[1]} shares/10 is not direct stock delivered"}

def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);return list(r),list(r.fieldnames or [])
def csvwrite(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def run(out=OUT,base=BASE):
 if out.exists():raise FileExistsError(out)
 pack_manifest=json.loads((PACKET/'manifest.json').read_text())['files']
 events,ef=csvread(base/'event_decisions.csv');terms,tf=csvread(base/'literal_actual_holder_terms.csv')
 em={(r['instrument_id'],r['trade_date']):r for r in events};termmap={(r.get('instrument_id'),r.get('trade_date')):r for r in terms}
 if len(events)!=189 or len(terms)!=234:raise ValueError('v14 base counts changed')
 audit=[]
 for c in CASES:
  key=(c['id'],c['date']);e=em.get(key)
  if not e or e['status']!='CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS':raise ValueError(f'v14 event status mismatch {key}')
  source_path=PACKET/c['file'];binary=PACKET/c['binary']
  for p in (source_path,binary):
   rel=str(p.relative_to(PACKET))
   if pack_manifest.get(rel)!=sha(p):raise ValueError(f'source manifest mismatch: {rel}')
  prior_text=None;prior_binary=None;prior_hash=None
  if c.get('prior_article'):
   prior_text=CNINFO/'text'/f"{c['prior_article']}.txt";prior_binary=CNINFO/'pdf'/f"{c['prior_article']}.pdf"
   cn_manifest=json.loads((CNINFO/'manifest.json').read_text())['files']
   for p in (prior_text,prior_binary):
    if cn_manifest.get(str(p.relative_to(CNINFO)))!=sha(p):raise ValueError('CNI prior share-plan source is unbound')
   prior_hash={'article':c['prior_article'],'text_sha256':sha(prior_text),'pdf_sha256':sha(prior_binary)}
  parsed=parse(c,source_path.read_text(encoding='utf-8',errors='replace'),prior_text.read_text(encoding='utf-8',errors='replace') if prior_text else None)
  bonus=parsed['share'];stock_status='UNAMBIGUOUS_FLOATING_SHARE_RATIO' if bonus else 'EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION'
  if c['id']=='sh.600785':stock_status='EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION'
  e.update(status=stock_status,unambiguous_actual_bonus=str(bonus),holder_ratio_per_existing_share=str(bonus),holder_capital_reserve_shares_per_10=str(sum(Decimal(x['shares_per_ten']) for x in parsed['components'] if 'capital_reserve' in x['class'])),holder_surplus_reserve_shares_per_10='0',holder_total_shares_per_10=str(parsed['per_ten']),holder_record_date=parsed['record'],holder_credit_date=parsed['listing'],holder_new_shares_list_date=parsed['listing'],holder_source_article_codes=c['pdf_ref'],holder_source_original_sha256=sha(binary),holder_source_text_sha256=sha(source_path),holder_explicit_gross_cash_receivable_per_share='',holder_cash_currency='',holder_cash_status='NOT_CLAIMED_BY_SHARE_ONLY_AUDIT',holder_cash_payment_date='',holder_scope='公告所述方案实施登记日符合条件的股东；组件范围见literal terms',holder_scheme_grammar='reform_direct_share_components_with_nonshare_terms_separate',holder_dates_scope='issuer notice dates; no account-level receipt proof',holder_share_components_json=json.dumps(parsed['components'],ensure_ascii=False,sort_keys=True),holder_other_rights_and_nonshare_terms_json=json.dumps(parsed['separate_nonshare_terms'],ensure_ascii=False,sort_keys=True),full_historical_wealth_certified='False',account_level_rounding_certified='False')
  if key in termmap:
   row=termmap[key]
  else:
   row={k:'' for k in tf};row.update(instrument_id=c['id'],trade_date=c['date']);terms.append(row);termmap[key]=row
  terms_data={'effective_dates':json.dumps({'record_date':parsed['record'],'share_listing_date':parsed['listing'] or None},sort_keys=True),'article_code':c['pdf_ref'],'pdf_sha256':sha(binary),'text_sha256':sha(source_path),'actual_floating_bonus':str(bonus),'share_ratio_ambiguous':'False','whole_document_unambiguous_bonus':'True','whole_document_share_ratio_ambiguous':'False','current_plan_summary_json':json.dumps({'scope':e['holder_scope'],'direct_new_shares_per_old_share':str(bonus),'direct_share_components':parsed['components'],'separate_nonshare_terms':parsed['separate_nonshare_terms'],'prior_share_action':parsed.get('prior_share_action'),'comparison_only':parsed['comparison_only'],'source_limitation':'Eastmoney mirror; not direct issuer/CNINFO host' if c['id']=='sh.600608' else ''},ensure_ascii=False,sort_keys=True),'literal_share_terms_json':json.dumps([{'bonus':float(bonus),'method':'direct actual holder stock components only','printed_per_ten':str(parsed['per_ten']),'printed_decimal_places':len(str(parsed['per_ten']).split('.')[1]) if '.' in str(parsed['per_ten']) else 0,'approximate_phrase':False,'company_total_capital_is_not_holder_bonus':True}] if bonus else [],ensure_ascii=False,sort_keys=True),'original_holder_stock_exclusions_json':json.dumps({'separate_nonshare_terms':parsed['separate_nonshare_terms'],'comparison_only':parsed['comparison_only'],'prior_share_action':parsed.get('prior_share_action')},ensure_ascii=False,sort_keys=True),'actual_holder_cash_verified':'False','cash_receipt_date_verified':'False','share_delivery_date_verified':'False','contemporaneous_download_receipt_proved':'False','may_use_as_order_time_evidence':'False','company_total_capital_is_not_holder_entitlement':'True','full_physical_account_admission':'False','source_text_path':str(source_path.relative_to(ROOT)),'source_pdf_path':str(binary.relative_to(ROOT)),'holder_scope':e['holder_scope'],'holder_scheme_grammar':'reform_direct_share_components_with_nonshare_terms_separate','explicit_gross_cash_receivable_per_share':'','cash_status':'NOT_CLAIMED_BY_SHARE_ONLY_AUDIT','source_phrases':json.dumps(parsed['components'],ensure_ascii=False),'holder_share_components_json':json.dumps(parsed['components'],ensure_ascii=False,sort_keys=True),'holder_other_rights_and_nonshare_terms_json':json.dumps(parsed['separate_nonshare_terms'],ensure_ascii=False,sort_keys=True)}
  # Keep market-series columns from the previous row intact (especially for 600095 in future overlays).
  row.update(terms_data)
  audit.append({'instrument_id':c['id'],'trade_date':c['date'],'article':c['pdf_ref'],'source_original_sha256':sha(binary),'source_text_sha256':sha(source_path),'source_original_path':str(binary.relative_to(ROOT)),'source_text_path':str(source_path.relative_to(ROOT)),'source_manifest_sha256':sha(PACKET/'manifest.json'),'prior_share_article_json':json.dumps(prior_hash,ensure_ascii=False) if prior_hash else '', 'status':stock_status,'direct_new_shares_per_old_share':str(bonus),'direct_share_components_json':json.dumps(parsed['components'],ensure_ascii=False,sort_keys=True),'separate_nonshare_terms_json':json.dumps(parsed['separate_nonshare_terms'],ensure_ascii=False,sort_keys=True),'previous_action_excluded_json':json.dumps(parsed.get('prior_share_action'),ensure_ascii=False,sort_keys=True),'comparison_only':parsed['comparison_only'],'source_limitation':'mirror source; nonexchange-hosted' if c['id']=='sh.600608' else ''})
 ef += ['holder_share_components_json','holder_other_rights_and_nonshare_terms_json']
 tf += ['holder_share_components_json','holder_other_rights_and_nonshare_terms_json']
 out.mkdir(parents=True)
 csvwrite(out/'event_decisions.csv',events,ef);csvwrite(out/'literal_actual_holder_terms.csv',terms,tf)
 csvwrite(out/'source_plan_terms.csv',audit,list(audit[0]))
 summary={'schema':'actual_holder_entitlement_overlay_v15_v8_compatible','base_version':'actual-holder-entitlement-audit-20261209-v14','base_manifest_sha256':sha(base/'manifest.json'),'events':len(events),'literal_holder_term_rows':len(terms),'processed_keys':[{'instrument_id':c['id'],'trade_date':c['date']} for c in CASES],'direct_stock_positive_cases':3,'explicit_current_event_no_direct_stock_cases':1,'current_event_status_counts':{s:sum(r['status']==s for r in events) for s in sorted({r['status'] for r in events})},'nonshare_equivalence_never_added_to_stock':True,'cash_receipt_proven':False,'full_historical_wealth_certified':False,'physical_account_admission':False,'source_packet_manifest_sha256':sha(PACKET/'manifest.json'),'source_code_sha256':sha(Path(__file__)),'prior_600785_manifest_sha256':sha(CNINFO/'manifest.json'),'strategy_test_state':'SEALED'}
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'summary_v14.json').write_bytes((base/'summary.json').read_bytes())
 (out/'manifest.json').write_text(json.dumps({'files':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}},indent=2)+'\n',encoding='utf-8')
 return summary

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--base',type=Path,default=BASE);a.add_argument('--output',type=Path,default=OUT);x=a.parse_args();print(json.dumps(run(x.output,x.base),ensure_ascii=False,indent=2))
