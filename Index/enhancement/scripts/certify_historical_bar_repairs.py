"""Certify traded-bar restorations and explicitly corroborated price corrections.

An independent printed bar restores a false halt only after unit calibration and
an affine-adjustment control. Existing active quotes require a third source to
agree; a vendor discrepancy alone never replaces them. No intraday fill is made.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from index_build.history_market import affine_quote_certificate
from index_build.history_quality import parse_bounded_sohu,resolve_uniform_sohu_schema
from index_build.sources import digest
from collect_full_history_evidence import SOURCE,write,decode_json
from audit_full_history import validate_files


def run(audit,controls,third,actions,output):
    if output.exists():raise ValueError('Use a new immutable bar-certificate directory')
    for p in [audit,controls,third,actions]:validate_files(p)
    output.mkdir(parents=True)
    proposed=pd.read_csv(audit/'proposed_bar_repairs.csv',float_precision='round_trip');conflicts=pd.read_csv(audit/'active_quote_discrepancies.csv',float_precision='round_trip')
    cols=['security_id','instrument_id','trade_date','session_id','open','high','low','close','pre_close','pct_chg','volume','amount','observed_trade','trade_status']
    native=pd.read_parquet(SOURCE/'history.parquet',columns=cols)
    if native.trade_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Reserved stock observations forbidden')
    native.trade_date=native.trade_date.dt.strftime('%Y-%m-%d')
    sys.path.insert(0,str(SOURCE.parents[2]/'src'))
    from quant_research.differential_actions import nominal_terms,ex_dates
    import re
    event_sources={}
    notices=pd.read_csv(actions/'notices.csv')
    receipts=pd.read_csv(actions/'document_receipts.csv').set_index('article_code')
    for n in notices.drop_duplicates(['instrument_id','article_code']).itertuples(index=False):
        if n.instrument_id not in set(proposed.instrument_id) or '实施' not in n.title or not any(v in n.title for v in ['分红','分派','分配']):continue
        if n.article_code not in receipts.index or receipts.loc[n.article_code,'status']!='CAPTURED':continue
        path=actions/'text'/f'{n.article_code}.txt';text=path.read_text()
        if not re.search(r'(?<!\d)'+n.instrument_id[3:]+r'(?!\d)',text.split('\f',1)[0]):continue
        terms=nominal_terms(text)
        if not terms:continue
        for day in ex_dates(text):
            if day<n.notice_date:continue
            key=(n.instrument_id,day);value=dict(cash=terms['cash'],bonus=terms['bonus'],
                article_code=n.article_code,pdf_sha256=receipts.loc[n.article_code,'pdf_sha256'],notice_date=n.notice_date)
            if key in event_sources and any(abs(event_sources[key][v]-value[v])>1e-10 for v in ['cash','bonus']):raise ValueError('Conflicting actual distribution terms')
            event_sources[key]=value
    repairs=[];unproved=[];retained=[]
    def control(code,day):
        root=controls/'selected';stem=f'{code}_{day}'
        paths=[root/f'{stem}_{n}.json' for n in ['raw','hfq']]
        if not all(p.exists() for p in paths):return None
        raw,hfq=[json.loads(p.read_text()) for p in paths]
        if not all(r[0]<=day<'2025-01-01' for r in raw+hfq):raise ValueError('Out-of-bounds source controls')
        return raw,hfq,paths
    for row in proposed.itertuples(index=False):
        c=control(row.instrument_id,row.trade_date)
        if not c:
            unproved.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,reason='missing_bounded_adjustment_controls'));continue
        raw,hfq,paths=c;raw=sorted(raw,key=lambda r:r[0]);at=next(i for i,r in enumerate(raw) if r[0]==row.trade_date)
        if at<2:
            unproved.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,reason='insufficient_previous_traded_controls'));continue
        selected=raw[max(0,at-7):at+1]
        # Undo only independently announced cash/stock distributions when testing
        # the provider's affine basis across an actual ex-date.
        transformed=[];stock=1.;cash=0.;used=[]
        for bar in selected:
            event=event_sources.get((row.instrument_id,bar[0]))
            if event and bar[0]>selected[0][0]:
                cash+=stock*event['cash'];stock*=1+event['bonus'];used.append(dict(effective_date=bar[0],**event))
            adjusted=list(bar)
            for k in [1,2,3,4]:adjusted[k]=str(stock*float(bar[k])+cash)
            transformed.append(adjusted)
        proof=affine_quote_certificate(transformed,hfq)
        if not proof['compatible']:
            unproved.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,reason='source_adjustment_changed_requires_primary_action'));continue
        quote=raw[at];mapping=dict(open=1,close=2,high=3,low=4)
        if not all(abs(float(quote[k])-getattr(row,'new_'+n))<1e-9 for n,k in mapping.items()):raise ValueError('Independent captures disagree on restored OHLC')
        item=row._asdict();event=event_sources.get((row.instrument_id,row.trade_date));reference=float(raw[at-1][2])
        if event:reference=(reference-event['cash'])/(1+event['bonus'])
        item.update(new_pre_close=reference,
            new_pct_chg=100*(float(quote[2])/reference-1),kind='primary_document' if event else 'independent_ordinary_reference',
            primary_action_controls_json=json.dumps(used),
            proof_mode='calibrated_raw_bar_and_primary_action_adjustment' if event else 'calibrated_raw_bar_and_constant_affine_adjustment',
            preceding_independent_trade_date=raw[at-1][0],affine_control_json=json.dumps(proof),
            raw_control_sha256=digest(paths[0]),hfq_control_sha256=digest(paths[1]),
            reference_admission_status='CERTIFIED_ORDINARY_RAW_REFERENCE',physical_entitlement_proved=False)
        repairs.append(item)
    # Require a third source for active quote discrepancies, including those that
    # support retaining the original value rather than overwriting it.
    for (code,day),part in conflicts.groupby(['instrument_id','trade_date']):
        path=third/'quotes'/f'{code}_{day}.json'
        try:
            payload=decode_json(path.read_bytes())
            q=parse_bounded_sohu(payload,'2006-01-01',day);q=q.loc[q.trade_date.eq(day)]
            if len(q)==1 and not q.reference_consistent.item():
                full,format_proof=resolve_uniform_sohu_schema(payload,'2006-01-01',day)
                q=full.loc[full.trade_date.eq(day)]
            if len(q)!=1 or not q.reference_consistent.item():raise ValueError('No valid exact-date third quote')
        except Exception as e:
            unproved.append(dict(instrument_id=code,trade_date=day,reason='third_source_not_verified',error=type(e).__name__));continue
        original=native.loc[native.instrument_id.eq(code)&native.trade_date.eq(day)]
        if len(original)!=1:raise ValueError('Ambiguous native price-correction identity')
        old=original.iloc[0];patch={};reference=float(q.pre_close.item())
        for r in part.itertuples(index=False):
            value=float(q[r.column].item())
            if abs(value-r.native_value)<1e-9:
                retained.append(dict(instrument_id=code,trade_date=day,column=r.column,native_value=r.native_value,
                    rejected_independent_value=r.independent_value,third_source_sha256=digest(path),decision='RETAIN_ORIGINAL_THIRD_SOURCE_AGREES'))
            elif abs(value-r.independent_value)<1e-9:patch[r.column]=value
            else:unproved.append(dict(instrument_id=code,trade_date=day,column=r.column,reason='three_way_price_disagreement'))
        if not patch:continue
        # A changed close requires a corroborated day reference. The native
        # reference must already agree with the independently published quote.
        if 'close' in patch and abs(float(old.pre_close)-reference)>1e-8:
            unproved.append(dict(instrument_id=code,trade_date=day,reason='active_close_reference_disagrees'));continue
        item=dict(security_id=old.security_id,instrument_id=code,trade_date=day,
            old_observed_trade=bool(old.observed_trade),new_observed_trade=bool(old.observed_trade),
            old_trade_status=int(old.trade_status),new_trade_status=int(old.trade_status),
            old_pre_close=old.pre_close,new_pre_close=old.pre_close,old_pct_chg=old.pct_chg,
            new_pct_chg=100*(patch.get('close',old.close)/reference-1) if 'close' in patch else old.pct_chg,
            kind='third_source_corroborated_price_correction',proof_mode='two_independent_quoted_prices_agree',
            third_source_sha256=digest(path),execution_intraday_evidence_created=False)
        for n in ['open','high','low','close','volume','amount']:item['old_'+n]=old[n];item['new_'+n]=patch.get(n,old[n])
        repairs.append(item)
    f=pd.DataFrame(repairs)
    if f.duplicated(['security_id','trade_date']).any():raise ValueError('Conflicting restored bars')
    f.to_csv(output/'certified_bar_repairs.csv',index=False);f.to_parquet(output/'certified_bar_repairs.parquet',index=False)
    pd.DataFrame(unproved).to_csv(output/'unproved_bar_cases.csv',index=False);pd.DataFrame(retained).to_csv(output/'retained_original_quotes.csv',index=False)
    write(output/'summary.json',dict(certified_bars=len(f),certified_by_kind=f.kind.value_counts().to_dict(),
        retained_original_price_fields=len(retained),unproved_cases=len(unproved),candidate_promoted=False,
        opening_auction_capacity_proved=False,new_fits=0,new_backtests=0,decoded_reserved_market_rows=0))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),
        source_manifests={str(p):digest(p/'manifest.json') for p in [audit,controls,third,actions]},
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Certified bars',len(f),'unproved cases',len(unproved),'original fields retained',len(retained),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','controls','third','actions','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.controls,a.third,a.actions,a.output)
