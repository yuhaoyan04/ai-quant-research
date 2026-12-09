#!/usr/bin/env python3
"""Reparse nine archived issuer plans and overlay holder entitlements on v11.

Only issuer plan prose is consumed. Market prices and quote formulas are never
read. Cash fields describe declared receivables, not payment receipt.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, shutil
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "enhancement/data"
BASE = DATA / "actual-holder-entitlement-audit-20261209-v11"
OUT = DATA / "actual-holder-entitlement-audit-20261209-v12"
SOURCE_ROOTS = [DATA / "remaining-connection-sources-20261208-v1",
                DATA / "recovered-company-action-title-originals-20261208-v1",
                DATA / "remaining-cninfo-proofs-20261208-v3"]
CASES = [
 {"id":"sz.000425","date":"2011-03-16","article":"AN201203020004761044","grammar":"closed_per_ten_stock_cash","scope":"全体登记股东","stock":"1","cash":"0.12","record":"2011-03-15","effective":"2011-03-16","cash_pay":"2011-03-23","stock_list":"2011-03-16","required":["每10股送10股派1.20元人民币","股权登记日为：2011年3月15日","所送红股于2011年3月16日"]},
 {"id":"sh.601318","date":"2018-06-07","article":"AN201805301150460032","grammar":"two_leg_aggregate_cash_only","scope":"A股登记股东","stock":"0","cash":"1.20","record":"2018-06-06","effective":"2018-06-07","cash_pay":"2018-06-07","stock_list":"","required":["每股合计派发现金红利人民币 1.20 元","年度末期股息，每股派发现金红利人民币 1.00 元","每股派发现金人民币 0.20 元"]},
 {"id":"sh.600317","date":"2014-06-16","article":"AN201406090006025712","grammar":"explicit_public_holder_cash_reserve_summary","scope":"除控股股东营口港务集团外的持有人；全体股东公积金转增按每10股20股","stock":"2","cash":"0.529","record":"2014-06-13","effective":"2014-06-16","cash_pay":"2014-06-16","stock_list":"2014-06-16","required":["每股转增股数                                       2","每股现金红利（扣税前）                                                   0.529","股权登记日                               2014 年 6 月 13 日"]},
 {"id":"sh.600305","date":"2008-05-30","article":"AN201202280004278169","grammar":"explicit_public_holder_cash_compensation","scope":"无限售条件流通股股东；不含控股股东江苏恒顺集团","stock":"0","cash":"0.15596","record":"2008-05-29","effective":"2008-05-30","cash_pay":"2008-06-05","stock_list":"","required":["无限售条件流通股股东实际每股可派发现金红利 0.15596 元(含税)","每 10 股实际可派发现金股利 1.5596 元","股权登记日：2008 年 5 月 29 日"]},
 {"id":"sh.601600","date":"2007-10-24","article":"AN201202270004092641","grammar":"declared_aggregate_interim_and_special_cash_only","scope":"全体股东","stock":"0","cash":"0.15","record":"2007-10-23","effective":"2007-10-24","cash_pay":"2007-10-31","stock_list":"","required":["向全体股东每股派发中期现金红利及特别股息总计 0.15 元人民币","股权登记日：2007 年 10 月 23 日"]},
 {"id":"sh.601088","date":"2017-09-01","article":"AN201707020686722984","grammar":"two_leg_aggregate_cash_only","scope":"A股登记股东","stock":"0","cash":"2.970","record":"2017-07-07","effective":"2017-07-10","cash_pay":"2017-07-10","stock_list":"","required":["合计派发现金股息每股人民币 2.970 元","现金每股人民币 0.460 元","现金每股人民币 2.510 元"]},
 {"id":"sh.600741","date":"2010-06-18","article":"AN201203010004619190","grammar":"asset_sale_and_annual_public_cash","scope":"除控股股东上海汽车工业集团外其他股东","stock":"0","cash":"0.3241","record":"2010-06-17","effective":"2010-06-18","cash_pay":"2010-06-24","stock_list":"","required":["扣税前每 10 股现金红利 0.491 元","扣税前每 10 股现金红利 2.75 元","以上分红派息股权登记日均为：2010 年 6 月 17 日"]},
 {"id":"sh.600893","date":"2009-06-12","article":"AN201202280004429654","grammar":"transitional_and_annual_public_cash","scope":"除控股股东西航集团外的其他股东","stock":"0","cash":"0.101","record":"2009-06-11","effective":"2009-06-12","cash_pay":"2009-06-18","stock_list":"","required":["向除西航集团外的其他股东每股派发现金红利0.101元","每10股派送现金0.23","每 10 股派送 2008 年度现金红利 0.78 元"]},
 {"id":"sz.000610","date":"2007-07-09","article":"AN201202270004137302","grammar":"cash_after_separately_dated_capital_increase","scope":"2007-07-06现金登记日登记股东；7月5日转增先行完成","stock":"0","cash":"0.0085184","record":"2007-07-06","effective":"2007-07-09","cash_pay":"2007-07-09","stock_list":"","required":["资本公积转增股本除权日：2007 年 7 月 5 日","资本公积转增股本前的总股本 167,597,900 股","每 10 股派送现金红利 0.085184 元","派送现金红利股权登记日：2007 年 7 月 6 日"]},
 {"id":"sh.600313","date":"2007-12-24","article":"AN201202270004064601","grammar":"reform_float_holder_stock_per_ten","scope":"方案实施登记日登记的全体流通股股东","stock":"0.65","cash":"0","record":"2007-12-20","effective":"2007-12-24","cash_pay":"","stock_list":"2007-12-24","required":["方案实施A 股股权登记日为 2007 年 12 月 20 日"]},
 {"id":"sh.600379","date":"2007-11-05","article":"AN201202270004083561","supplemental_articles":["CNI34971261"],"grammar":"reform_float_holder_stock_per_ten","scope":"方案实施登记日登记的全体流通股股东","stock":"0.41361","cash":"0","record":"2007-11-01","effective":"2007-11-05","cash_pay":"","stock_list":"2007-11-05","required":["方案实施 A 股股权登记日为 2007 年 11 月 1 日"]},
]

def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()
def source(article):
    for root in SOURCE_ROOTS:
        t=root/"text"/(article+".txt"); p=root/"pdf"/(article+".pdf")
        if t.exists() and p.exists(): return t,p
    raise FileNotFoundError(article)
def require_source_text(text,c):
    missing=[s for s in c["required"] if s not in text]
    if missing: raise ValueError(f'{c["article"]}: source prose did not match grammar: {missing}')
    # Guard against competing numerical terms with the same holder scope.
    if c["id"]=="sz.000610" and "资本公积转增股本除权日：2007 年 7 月 5 日" not in text:
        raise ValueError("000610's preceding share increase date is unresolved")

def parse_plan_terms(text,c):
    """Extract declared gross cash/stock values from the matched issuer text."""
    rules={
      'sh.600313':lambda: (re.search(r'每持有\s*10\s*股流通股将获得\s*([\d.]+)\s*股的转增股份',text), lambda m:(Decimal(m[1])/10,Decimal(0))),
      'sh.600379':lambda: (re.search(r'每持有\s*10\s*股流通股将获得\s*([\d.]+)\s*股的转增股份',text), lambda m:(Decimal(m[1])/10,Decimal(0))),
      'sz.000425':lambda: (re.search(r'每10股送([\d.]+)股派([\d.]+)元人民币（含税',text), lambda m:(Decimal(m[1])/10,Decimal(m[2])/10)),
      'sh.601318':lambda: (re.search(r'年度末期股息，每股派发现金红利人民币\s*([\d.]+)\s*元（含税）.*?每股派发现金人民币\s*([\d.]+)\s*元（含税）',text,re.S), lambda m:(Decimal(0),Decimal(m[1])+Decimal(m[2]))),
      'sh.600317':lambda: (re.search(r'每股转增股数\s+([\d.]+).*?每股现金红利（扣税前）\s+([\d.]+)',text,re.S), lambda m:(Decimal(m[1]),Decimal(m[2]))),
      'sh.600305':lambda: (re.search(r'无限售条件流通股股东实际每股可派发现金红利\s*([\d.]+)\s*元[（(]含税[）)]',text), lambda m:(Decimal(0),Decimal(m[1]))),
      'sh.601600':lambda: (re.search(r'向全体股东每股派发中期现金红利及特别股息总计\s*([\d.]+)\s*元人民币',text), lambda m:(Decimal(0),Decimal(m[1]))),
      'sh.601088':lambda: (re.search(r'现金每股人民币\s*([\d.]+)\s*元.*?现金每股人民币\s*([\d.]+)\s*元',text,re.S), lambda m:(Decimal(0),Decimal(m[1])+Decimal(m[2]))),
      'sh.600741':lambda: (re.search(r'扣税前每\s*10\s*股现金红利\s*([\d.]+)\s*元.*?扣税前每\s*10\s*股现金红利\s*([\d.]+)\s*元',text,re.S), lambda m:(Decimal(0),(Decimal(m[1])+Decimal(m[2]))/10)),
      'sh.600893':lambda: (re.search(r'每\s*10\s*股派送现金\s*([\d.]+).*?每\s*10\s*股派送\s*2008\s*年度现金红利\s*([\d.]+)',text,re.S), lambda m:(Decimal(0),(Decimal(m[1])+Decimal(m[2]))/10)),
      'sz.000610':lambda: (re.search(r'资本公积转增股本后.*?每\s*10\s*股派(?:送|发)现金红利\s*([\d.]+)\s*元',text,re.S), lambda m:(Decimal(0),Decimal(m[1])/10)),
    }
    if c['id'] not in rules: raise ValueError('no source grammar registered')
    match,convert=rules[c['id']]()
    if match is None: raise ValueError(f"{c['article']}: numeric source grammar not parsed")
    stock,cash=convert(match)
    if stock!=Decimal(c['stock']) or cash!=Decimal(c['cash']):
        raise ValueError(f"{c['article']}: parsed source values {stock}/{cash} disagree with reviewed overlay {c['stock']}/{c['cash']}")
    return str(stock),format(cash,'f')

def readcsv(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f)), list(csv.DictReader(p.open(encoding="utf-8-sig",newline="")).fieldnames or [])
def writecsv(p,rows,fields):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def display_path(p):
    try: return str(p.relative_to(ROOT))
    except ValueError: return str(p)

def build(out=OUT, base=BASE):
    if out.exists(): raise FileExistsError(f"refusing to overwrite {out}")
    ev,ef=readcsv(base/"event_decisions.csv"); terms,tf=readcsv(base/"literal_actual_holder_terms.csv")
    evmap={(r['instrument_id'],r['trade_date']):r for r in ev}
    termkeys={(r['instrument_id'],r['trade_date']) for r in terms}
    byevent={(c['id'],c['date']):c for c in CASES}
    if len(byevent)!=11: raise AssertionError("expected eleven unique source-config cases (nine original candidates plus two source-led additions)")
    deferred=[]; source_audit=[]
    for c in CASES:
        key=(c['id'],c['date']); row=evmap.get(key)
        if not row or row['status']!='CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS': raise ValueError(f"base event mismatch {key}")
        t,p=source(c['article']); txt=t.read_text(encoding='utf-8',errors='replace'); require_source_text(txt,c)
        parsed_stock,parsed_cash=parse_plan_terms(txt,c)
        c['stock'],c['cash']=parsed_stock,parsed_cash
        c['text_sha256']=sha(t); c['pdf_sha256']=sha(p); c['text_path']=display_path(t); c['pdf_path']=display_path(p)
        c['supplemental_sources']=[]
        for article in c.get('supplemental_articles',[]):
            st,sp=source(article); c['supplemental_sources'].append({'article':article,'text_sha256':sha(st),'pdf_sha256':sha(sp),'text_path':display_path(st),'pdf_path':display_path(sp)})
        # A scheme document only applies to the case if its implementation date
        # is the audited event date. In particular 601088's July cash dates do
        # not identify the separate September 1 case.
        if c['effective'] and c['effective'] != c['date']:
            deferred.append({'instrument_id':c['id'],'case_trade_date':c['date'],'article':c['article'],'issuer_ex_date':c['effective'],'record_date':c['record'],'reason':'source entitlement date differs from audited event date; terms retained as dated source-only evidence, not attached to this event'})
            source_audit.append({'instrument_id':c['id'],'case_trade_date':c['date'],'source_article':c['article'],'source_text_sha256':c['text_sha256'],'source_pdf_sha256':c['pdf_sha256'],'source_text_path':c['text_path'],'holder_scope':c['scope'],'scheme_grammar':c['grammar'],'stock_per_old_share':c['stock'],'gross_cash_cny_per_old_share':c['cash'],'record_date':c['record'],'ex_date':c['effective'],'cash_payment_date':c['cash_pay'],'terms_attached_to_case':'False','cash_receipt_proven':'False'})
            continue
        source_audit.append({'instrument_id':c['id'],'case_trade_date':c['date'],'source_article':c['article'],'source_text_sha256':c['text_sha256'],'source_pdf_sha256':c['pdf_sha256'],'source_text_path':c['text_path'],'holder_scope':c['scope'],'scheme_grammar':c['grammar'],'stock_per_old_share':c['stock'],'gross_cash_cny_per_old_share':c['cash'],'record_date':c['record'],'ex_date':c['effective'],'cash_payment_date':c['cash_pay'],'terms_attached_to_case':'True','cash_receipt_proven':'False'})
        bonus=float(c['stock'])
        if bonus:
            row.update(status='UNAMBIGUOUS_FLOATING_SHARE_RATIO',unambiguous_actual_bonus=c['stock'],cash_and_delivery_terms_still_required='True',holder_ratio_per_existing_share=c['stock'],holder_total_shares_per_10=str(float(c['stock'])*10),holder_record_date=c['record'],holder_credit_date='',holder_new_shares_list_date=c['stock_list'],holder_source_article_codes=c['article'],holder_source_original_sha256=c['pdf_sha256'],holder_source_text_sha256=c['text_sha256'])
        else:
            row.update(status='EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION',unambiguous_actual_bonus='0',cash_and_delivery_terms_still_required='True',holder_ratio_per_existing_share='0',holder_total_shares_per_10='0',holder_record_date=c['record'],holder_credit_date='',holder_new_shares_list_date='',holder_source_article_codes=c['article'],holder_source_original_sha256=c['pdf_sha256'],holder_source_text_sha256=c['text_sha256'])
        row.update(holder_explicit_gross_cash_receivable_per_share=c['cash'],holder_cash_currency='CNY',holder_cash_status='DECLARED_RECEIVABLE_ONLY',holder_cash_payment_date=c['cash_pay'],holder_scope=c['scope'],holder_scheme_grammar=c['grammar'],holder_dates_scope='issuer announcement terms; no account-level receipt proof',full_historical_wealth_certified='False',account_level_rounding_certified='False')
        if key in termkeys: raise ValueError(f"duplicate holder literal row {key}")
        terms.append({
            'instrument_id':c['id'],'trade_date':c['date'],'effective_dates':json.dumps({'record_date':c['record'],'ex_date':c['effective'],'cash_payment_date':c['cash_pay'],'share_listing_date':c['stock_list'] or None},ensure_ascii=False,sort_keys=True),
            'article_code':c['article'],'pdf_sha256':c['pdf_sha256'],'text_sha256':c['text_sha256'],'actual_floating_bonus':c['stock'],'share_ratio_ambiguous':'False','whole_document_unambiguous_bonus':'True','whole_document_share_ratio_ambiguous':'False',
            'current_plan_summary_json':json.dumps({'scope':c['scope'],'grammar':c['grammar'],'stock_shares_per_existing_share':c['stock'],'gross_cash_receivable_cny_per_existing_share':c['cash'],'cash_only_receivable_not_receipt':True,'supplemental_sources':c['supplemental_sources']},ensure_ascii=False,sort_keys=True),
            'literal_share_terms_json':json.dumps({'share_shares_per_existing_share':c['stock'],'source_text_sha256':c['text_sha256'],'matched_source_phrases':c['required']},ensure_ascii=False,sort_keys=True),
            'original_holder_stock_exclusions_json':json.dumps({'excluded_scope':c['scope'],'ordinary_holder_new_share_ratio':c['stock'],'note':'terms parsed from issuer allocation text'},ensure_ascii=False,sort_keys=True),
            'actual_holder_cash_verified':'False','cash_receipt_date_verified':'False','share_delivery_date_verified':'False','contemporaneous_download_receipt_proved':'False','may_use_as_order_time_evidence':'False','company_total_capital_is_not_holder_entitlement':'True','full_physical_account_admission':'False'})
    ef += ['holder_explicit_gross_cash_receivable_per_share','holder_cash_currency','holder_cash_status','holder_cash_payment_date','holder_scope','holder_scheme_grammar','holder_dates_scope']
    tf += ['source_text_path','source_pdf_path','holder_scope','holder_scheme_grammar','explicit_gross_cash_receivable_per_share','cash_status','source_phrases']
    for r in terms:
        c=byevent.get((r['instrument_id'],r['trade_date']))
        if c: r.update(source_text_path=c['text_path'],source_pdf_path=c['pdf_path'],holder_scope=c['scope'],holder_scheme_grammar=c['grammar'],explicit_gross_cash_receivable_per_share=c['cash'],cash_status='DECLARED_RECEIVABLE_ONLY',source_phrases=json.dumps(c['required'],ensure_ascii=False))
    out.mkdir(parents=True)
    shutil.copy2(base/'summary.json',out/'summary_v11.json')
    writecsv(out/'event_decisions.csv',ev,ef); writecsv(out/'literal_actual_holder_terms.csv',terms,tf)
    applied=[c for c in CASES if (c['id'],c['date']) not in {(d['instrument_id'],d['case_trade_date']) for d in deferred}]
    summary={'schema':'actual_holder_entitlement_overlay_v12_v8_compatible','events':len(ev),'literal_holder_term_rows':len(terms),'changed_keys':[{'instrument_id':c['id'],'trade_date':c['date']} for c in applied], 'dated_source_terms_not_mapped_to_case':deferred,'new_share_allocations':sum(float(c['stock'])>0 for c in applied),'explicit_zero_holder_share_allocations':sum(float(c['stock'])==0 for c in applied),'cash_fields':'declared gross receivable only; no actual receipt claim','full_historical_wealth_certified':False,'physical_account_admission':False,'source_rule':'per-case grammar assertions against archived issuer announcement extracted text; source binaries and text SHA256 bound per case','source_manifest_inputs':{display_path(t):sha(t) for c in CASES for t in source(c['article'])}|{display_path(t):sha(t) for c in CASES for a in c.get('supplemental_articles',[]) for t in source(a)},'changed_status_counts':{s:sum(r['status']==s for r in ev) for s in sorted(set(r['status'] for r in ev))}}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    writecsv(out/'source_plan_terms.csv',source_audit,['instrument_id','case_trade_date','source_article','source_text_sha256','source_pdf_sha256','source_text_path','holder_scope','scheme_grammar','stock_per_old_share','gross_cash_cny_per_old_share','record_date','ex_date','cash_payment_date','terms_attached_to_case','cash_receipt_proven'])
    manifest={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out/'manifest.json').write_text(json.dumps({'files':manifest},indent=2)+'\n',encoding='utf-8')
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=OUT); ap.add_argument('--base',type=Path,default=BASE); a=ap.parse_args(); print(json.dumps(build(a.output,a.base),ensure_ascii=False,indent=2))
