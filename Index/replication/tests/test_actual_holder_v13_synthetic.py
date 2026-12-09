"""Public synthetic checks for source parsing, scope, and quote separation."""
import csv
import importlib.util
import json
from pathlib import Path

SCRIPT=Path(__file__).resolve().parents[2]/"enhancement/scripts/overlay_actual_holder_terms_v13.py"
SPEC=importlib.util.spec_from_file_location("holder_v13",SCRIPT)
v13=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(v13)

def source_text(case, quote="2.93"):
    if case['id']=='sh.600095':
        return f"流通股股东每持有10股流通股将获得由公司资本公积金定向转增的6.6股股份。股权登记日2006年7月26日。复牌新增股上市日2006年7月28日，除权参考价{quote}元。"
    if case['id']=='sh.600248':
        return "方案实施的股权登记日登记在册的流通股股东每持有10股流通股将获得定向转增的2.6838股的股份对价。同时控股股东租赁资产，预计合计取得6000万元租赁经营收益，相当于流通股股东每10股获得1.46股的对价。"
    return "公司流通股股东每10股获得非流通股支付的1股股份，获得公司公积金转增的1股股份，同时获得现金1.76元。流通股股东每10股获得1股转增的股份。流通股股东实际现金所得为每10股获得现金1.76元（含税，扣税后个人股东另述）。"

def test_quote_reference_never_changes_holder_stock_quantity():
    case=next(c for c in v13.CASES if c['id']=='sh.600095')
    first=v13.parse(source_text(case,'2.93'),case)
    altered=v13.parse(source_text(case,'3.11'),case)
    assert first['stock']==altered['stock']
    assert str(first['stock'])=='0.66'
    assert first['quote_reference']=='2.93' and altered['quote_reference']=='3.11'

def test_lease_equivalent_is_not_added_to_600248_direct_share_leg():
    case=next(c for c in v13.CASES if c['id']=='sh.600248')
    parsed=v13.parse(source_text(case),case)
    assert str(parsed['stock'])=='0.26838'
    assert parsed['cash']==0
    assert 'not additional stock' in parsed['note']

def test_000680_requires_both_separate_share_legs_and_gross_cash():
    case=next(c for c in v13.CASES if c['id']=='sz.000680')
    text=source_text(case)
    parsed=v13.parse(text,case)
    assert str(parsed['stock'])=='0.2' and str(parsed['cash'])=='0.176'
    bad=text.replace('获得公司公积金转增的1股股份','获得公司公积金转增的0股股份')
    try:v13.parse(bad,case)
    except ValueError:pass
    else:raise AssertionError('a missing one-share capital-reserve leg must not be certified')

def test_v13_overlay_uses_temp_189_row_base_and_keeps_600095_conflict(tmp_path):
    source=tmp_path/'source'
    for root in ('conn','cninfo','legacy'):
        for folder in ('text','pdf','original'):(source/root/folder).mkdir(parents=True)
    cases={c['id']:c for c in v13.CASES}
    for c in v13.CASES:
        primary='conn' if c['id']=='sh.600248' or c['id']=='sh.600095' else 'legacy'
        article=c['article']; text=source_text(c)
        (source/primary/'text'/f'{article}.txt').write_text(text,encoding='utf-8')
        bdir='original' if c['id']=='sz.000680' else 'pdf'
        (source/primary/bdir/f'{article}.bin' if bdir=='original' else source/primary/bdir/f'{article}.pdf').write_bytes(b'synthetic original bytes')
        if c.get('secondary'):
            (source/'cninfo'/'text'/f"{c['secondary']}.txt").write_text(text,encoding='utf-8')
            (source/'cninfo'/'pdf'/f"{c['secondary']}.pdf").write_bytes(b'synthetic secondary bytes')

    fields=['instrument_id','trade_date','status','unambiguous_actual_bonus','documents','cash_and_delivery_terms_still_required']
    events=[dict(instrument_id=c['id'],trade_date=c['date'],status='UNAMBIGUOUS_FLOATING_SHARE_RATIO' if c['id']=='sh.600095' else 'CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS',unambiguous_actual_bonus='0.66' if c['id']=='sh.600095' else '',documents='0',cash_and_delivery_terms_still_required='True') for c in v13.CASES]
    while len(events)<189:events.append(dict(instrument_id=f'synthetic.{len(events)}',trade_date='2000-01-01',status='CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS',unambiguous_actual_bonus='',documents='0',cash_and_delivery_terms_still_required='True'))
    term_fields=['instrument_id','trade_date','previous_date','previous_close','close','provider_reference','effective_dates','article_code','notice_date','pdf_url','pdf_sha256','text_sha256','actual_floating_bonus','share_ratio_ambiguous','whole_document_unambiguous_bonus','whole_document_share_ratio_ambiguous','current_plan_summary_json','literal_share_terms_json','original_holder_stock_exclusions_json','actual_holder_cash_verified','cash_receipt_date_verified','share_delivery_date_verified','contemporaneous_download_receipt_proved','may_use_as_order_time_evidence','company_total_capital_is_not_holder_entitlement','full_physical_account_admission']
    terms=[{k:'' for k in term_fields} for _ in range(232)]
    terms[0].update(instrument_id='sh.600095',trade_date='2006-07-28',provider_reference='3.52',actual_floating_bonus='0.66',literal_share_terms_json='[]')
    base=tmp_path/'base';base.mkdir()
    for name,rows,cols in [('event_decisions.csv',events,fields),('literal_actual_holder_terms.csv',terms,term_fields)]:
        with (base/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    (base/'summary.json').write_text('{}',encoding='utf-8')
    (base/'manifest.json').write_text(json.dumps({'files':{}}),encoding='utf-8')
    old=(v13.ROOT,v13.CONN,v13.CNINFO,v13.LEGACY)
    try:
        v13.ROOT=tmp_path;v13.CONN=source/'conn';v13.CNINFO=source/'cninfo';v13.LEGACY=source/'legacy'
        out=tmp_path/'out';summary=v13.run(out,base)
    finally:v13.ROOT,v13.CONN,v13.CNINFO,v13.LEGACY=old
    assert summary['events']==189 and summary['literal_holder_term_rows']==234
    out_terms=list(csv.DictReader((out/'literal_actual_holder_terms.csv').open(encoding='utf-8-sig')))
    holder=next(r for r in out_terms if r['instrument_id']=='sh.600095')
    assert holder['provider_reference']=='3.52' and holder['actual_floating_bonus']=='0.66'
    notes=json.loads(holder['current_plan_summary_json'])
    assert notes['issuer_official_quote_reference']=='2.93' and notes['quote_conflict_retained']=='True'
    assert len([r for r in out_terms if r['instrument_id']=='sh.600095'])==1

def test_v14_binds_synthetic_official_daily_and_keeps_reference_names_distinct(tmp_path):
    script=Path(__file__).resolve().parents[2]/"enhancement/scripts/retype_holder_quote_fields_v14.py"
    spec=importlib.util.spec_from_file_location('holder_v14',script)
    v14=importlib.util.module_from_spec(spec);spec.loader.exec_module(v14)
    base=tmp_path/'v13';base.mkdir()
    (base/'manifest.json').write_text(json.dumps({'files':{}}),encoding='utf-8')
    (base/'summary.json').write_text(json.dumps({'schema':'synthetic-v13','events':189}),encoding='utf-8')
    event_fields=['instrument_id','trade_date','status','unambiguous_actual_bonus','holder_explicit_gross_cash_receivable_per_share','holder_cash_status','issuer_official_reference_price_separate_from_holder_entitlement']
    events=[dict(instrument_id='sh.600095',trade_date='2006-07-28',status='UNAMBIGUOUS_FLOATING_SHARE_RATIO',unambiguous_actual_bonus='0.66',holder_explicit_gross_cash_receivable_per_share='0',holder_cash_status='DECLARED_RECEIVABLE_ONLY',issuer_official_reference_price_separate_from_holder_entitlement='2.93')]
    events += [dict(instrument_id=f'synthetic.{i}',trade_date='2000-01-01',status='CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS',unambiguous_actual_bonus='') for i in range(188)]
    term_fields=['instrument_id','trade_date','provider_reference','current_plan_summary_json','explicit_gross_cash_receivable_per_share','cash_status']
    terms=[dict(instrument_id='sh.600095',trade_date='2006-07-28',provider_reference='3.52',current_plan_summary_json=json.dumps({'issuer_official_quote_reference':'2.93','previous_provider_reference_preserved':'3.52'}),explicit_gross_cash_receivable_per_share='0',cash_status='DECLARED_RECEIVABLE_ONLY')]
    terms += [dict(instrument_id=f'synthetic.{i}',trade_date='2000-01-01') for i in range(233)]
    plan_fields=['instrument_id','trade_date','official_quote_reference','previous_provider_reference_preserved','gross_cash_cny_per_old_share','source_note']
    plans=[dict(instrument_id='sh.600095',trade_date='2006-07-28',official_quote_reference='2.93',previous_provider_reference_preserved='3.52',gross_cash_cny_per_old_share='0',source_note='synthetic')]
    for name,rows,cols in [('event_decisions.csv',events,event_fields),('literal_actual_holder_terms.csv',terms,term_fields),('source_plan_terms.csv',plans,plan_fields)]:
        with (base/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    daily=tmp_path/'daily';(daily/'original').mkdir(parents=True)
    payload={'result':[{'id':'600095','closeTxDate':'2006-07-28','last_close_price':3.52,'closePrice':3.19}]}
    raw=daily/'original/600095_2006-07-28.json';raw.write_text(json.dumps(payload),encoding='utf-8')
    import hashlib
    file_hash=hashlib.sha256(raw.read_bytes()).hexdigest()
    (daily/'manifest.json').write_text(json.dumps({'files':{'original/600095_2006-07-28.json':file_hash}}),encoding='utf-8')
    old_daily,old_file=v14.DAILY,v14.DAILY_FILE
    try:
        v14.DAILY=daily;v14.DAILY_FILE=raw
        out=tmp_path/'v14';v14.run(out,base)
    finally:v14.DAILY,v14.DAILY_FILE=old_daily,old_file
    out_events=list(csv.DictReader((out/'event_decisions.csv').open(encoding='utf-8-sig')))
    target=next(r for r in out_events if r['instrument_id']=='sh.600095')
    assert target['issuer_announced_reference']=='2.93' and target['exchange_traded_reference']=='3.52'
    assert 'issuer_official_reference_price_separate_from_holder_entitlement' not in target
    assert target['holder_explicit_gross_cash_receivable_per_share']==''
    out_terms=list(csv.DictReader((out/'literal_actual_holder_terms.csv').open(encoding='utf-8-sig')))
    holder=next(r for r in out_terms if r['instrument_id']=='sh.600095')
    assert holder['provider_reference']=='3.52' and holder['cash_status']=='NO_CASH_RECEIVABLE_STATED_IN_IMPLEMENTATION_NOTICE'
