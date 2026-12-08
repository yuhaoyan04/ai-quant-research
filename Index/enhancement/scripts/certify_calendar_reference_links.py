"""Certify historical quote proxies with complete actions and bounded raw quotes.

These certificates preserve native prices. They do not certify exact shareholder
cash, settlement, tax, contemporaneous receipts or physical-account returns.
"""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write,decode_json
from index_build.history_calendar_reference import calendar_reference_parameter_sets,parameter_set_reference_ticks
from index_build.history_quality import resolve_uniform_sohu_schema
from index_build.sources import digest


def run(candidate,fieldbook,quotes,output):
    if output.exists():raise ValueError('Use a fresh calendar/reference certificate packet')
    validate_files(fieldbook);validate_files(quotes)
    connections=pd.read_csv(fieldbook/'connection_decisions.csv',float_precision='round_trip')
    targets=connections.loc[connections.status.eq('CROSS_CHECKED_TERMS_EXPLAIN_REFERENCE')]
    if targets.empty or not targets.trade_date.lt('2025-01-01').all():raise ValueError('Historical complete-action reference cohort required')
    needed=set(targets.trade_date)|set(targets.previous_actual_date)
    h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','open','high','low','close',
        'pre_close','pct_chg','reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],
        filters=[('instrument_id','in',targets.instrument_id.tolist()),('trade_date','in',[pd.Timestamp(d) for d in needed])])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    events=pd.read_json(fieldbook/'event_fields.jsonl',lines=True,convert_dates=False)
    observations=pd.read_json(fieldbook/'source_observations.jsonl',lines=True,convert_dates=False)
    output.mkdir(parents=True);decisions=[];repairs=[];evidence=[]
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_calendar_reference',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    for r in targets.itertuples(index=False):
        try:
            native=h.loc[(r.instrument_id,r.trade_date)];previous=h.loc[(r.instrument_id,r.previous_actual_date)]
            if native.qfq_status!='unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:raise ValueError('Wrong native state or predecessor')
            if native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg:raise ValueError('Target already has raw-field changes')
            if previous.close!=r.previous_actual_close:raise ValueError('Actual predecessor changed')
            selected=events.loc[events.instrument_id.eq(r.instrument_id)&events.ex_date.gt(r.previous_actual_date)&events.ex_date.le(r.trade_date)]
            if len(selected)!=1 or not selected.complete_dated_fields.all():raise ValueError('Single complete ordinary event required')
            event=selected.iloc[0]
            if len(event.complete_source_families)<2:raise ValueError('Two complete independent source families required')
            records=observations.loc[observations.instrument_id.eq(r.instrument_id)&observations.ex_date.eq(event.ex_date)].to_dict('records')
            for rec in records:
                if digest(Path(rec['source_file']))!=rec['source_file_sha256']:raise ValueError('Action source changed')
            parameters=calendar_reference_parameter_sets(records)
            levels=parameter_set_reference_ticks(previous.close,parameters)
            # Determine all source-implied ticks before looking at the native
            # reference. A value chosen for its fit can never become a proof.
            if len(levels)!=1:raise ValueError('Reported parameter versions imply different quote ticks')
            raw=quotes/'quotes'/f'{r.instrument_id}.json';receipt=raw.with_suffix('.receipt.json')
            meta=json.loads(receipt.read_text());raw_sha=digest(raw)
            if meta['sha256']!=raw_sha or meta['params']['code']!='cn_'+r.instrument_id[3:]:raise ValueError('Wrong bounded quote identity')
            payload=decode_json(raw.read_bytes());days=[v[0] for v in payload[0]['hq']]
            start=pd.to_datetime(meta['params']['start'],format='%Y%m%d').date().isoformat()
            end=pd.to_datetime(meta['params']['end'],format='%Y%m%d').date().isoformat()
            if not '2006-01-01'<=start<=min(days)<=max(days)<=end<'2025-01-01':raise ValueError('Quote boundary violated')
            frame,schema=resolve_uniform_sohu_schema(payload,min(days),max(days))
            if len(schema['anchor_dates'])<2:raise ValueError('Insufficient whole-response schema controls')
            for day,row in [(r.trade_date,native),(r.previous_actual_date,previous)]:
                q=frame.loc[frame.trade_date.eq(day)]
                if len(q)!=1 or not q.reference_consistent.item():raise ValueError('Missing independently consistent dated quote')
                if any(abs(float(q[k].item())-float(row[k]))>1e-8 for k in ['open','high','low','close']):raise ValueError('Independent OHLC differs')
            q=frame.loc[frame.trade_date.eq(r.trade_date)].iloc[0]
            if abs(q.pre_close-native.pre_close)>1e-8 or Decimal(levels[0])!=Decimal(str(native.pre_close)):raise ValueError('Source-implied/native reference disagreement')
            if abs(q.pct_chg-native.pct_chg)>.05:raise ValueError('Independent reported percentage differs')
            notices=[]
            for rec in records:
                if rec['source_kind']!='cninfo':continue
                original=json.loads(Path(rec['source_file']).read_text())
                if original['code']!=r.instrument_id:raise ValueError('Wrong source calendar identity')
                notices.extend(str(v['F006D'])[:10] for v in original['records'] if str(v.get('F020D') or '')[:10]==event.ex_date and v.get('F006D'))
            if not notices or max(notices)>r.trade_date:raise ValueError('Missing dated implementation metadata')
            packet=dict(instrument_id=r.instrument_id,trade_date=r.trade_date,previous_actual_date=r.previous_actual_date,
                source_record_hashes=event.source_record_hashes,parameter_sets=[[str(v) for v in p] for p in parameters],
                source_implied_reference_ticks=levels,quote_sha256=raw_sha,quote_schema=schema,
                numeric_source_parameters_exactly_equal=len(parameters)==1,
                fieldbook_manifest_sha256=digest(fieldbook/'manifest.json'),contemporaneous_download_receipt_proved=False,
                actual_holder_cash_or_shares_certified=False,physical_entitlement_certified=False)
            evidence.append(packet)
            repairs.append(dict(security_id=native.security_id,instrument_id=r.instrument_id,trade_date=r.trade_date,
                previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,kind='dated_quote_and_action_terms',
                proof_mode='complete_calendar_terms_and_independent_bounded_quote_all_source_ticks_agree',
                quote_sha256=raw_sha,notice_date=max(notices),calendar_fieldbook_manifest_sha256=digest(fieldbook/'manifest.json'),
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,
                holder_share_ratio_must_not_be_inferred_from_reference=True,contemporaneous_download_receipt_proved=False,
                validation_availability='retrospective_registry_facts_not_order_time_receipt_proof'))
            status='REFERENCE_PROXY_CERTIFIED_NATIVE_PRICES_UNCHANGED';reason=None
        except (ValueError,KeyError,TypeError) as e:status='REQUIRES_SOURCE_REVIEW';reason=str(e)
        decisions.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(decisions).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_reference_proxy_only_not_physical_entitlements',target_connections=len(targets),
        certified=len(repairs),statuses=pd.DataFrame(decisions).status.value_counts().to_dict(),
        original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,
        new_fits=0,new_backtests=0,source_code_sha256=digest(Path(__file__)),
        candidate_history_sha256=digest(candidate/'history.parquet'),source_manifests={str(p):digest(p/'manifest.json') for p in [fieldbook,quotes]}))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Retrospective calendar/reference certificates',pd.DataFrame(decisions).status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','fieldbook','quotes','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.fieldbook,a.quotes,a.output)
