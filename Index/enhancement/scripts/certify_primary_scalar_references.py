"""Certify dated issuer quote references, without inventing holder distributions."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write,decode_json
from index_build.history_primary_levels import source_levels_at_tick
from index_build.history_quality import resolve_uniform_sohu_schema
from index_build.sources import digest


def run(candidate,inventory,primary,quotes,output):
    if output.exists():raise ValueError('Use fresh primary scalar quotation certificates')
    validate_files(primary);validate_files(quotes);validate_files(inventory.parent)
    keys=pd.read_csv(inventory);statements=pd.read_csv(primary/'all_explicit_source_statements.csv')
    if keys.trade_date.ge('2025-01-01').any():raise ValueError('Pre-2025 quotation evidence only')
    history_sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=history_sha:raise ValueError('Action inventory belongs to another history')
    dates=set(keys.trade_date)|set(keys.previous_actual_date)
    h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','open','high','low','close',
        'pre_close','pct_chg','reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],
        filters=[('instrument_id','in',keys.instrument_id.unique().tolist()),('trade_date','in',[pd.Timestamp(d) for d in dates])])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    parent=json.loads((primary/'summary.json').read_text());roots=[Path(p) for p in parent['source_manifests'] if (Path(p)/'pdf').is_dir()]
    output.mkdir(parents=True);repairs=[];decisions=[];evidence=[];source_reviews=[]
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_primary_levels',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    for target in keys.itertuples(index=False):
        group=statements.loc[statements.instrument_id.eq(target.instrument_id)&statements.trade_date.eq(target.trade_date)]
        current=[]
        for row in group.to_dict('records'):
            title=row['title'];explicit=row.get('source_explicit_effective_date')
            explicit=explicit if isinstance(explicit,str) else None
            dates=set(str(row['source_effective_dates']).split(';'))
            implementation=any(v in title for v in ['实施','除权','复牌','恢复上市'])
            excluded=any(v in title for v in ['草案','预案','法律意见','专项意见','财务顾问','核查意见','说明书','取消'])
            dated=row['target_date_supported'] and (explicit==target.trade_date or (explicit is None and dates=={target.trade_date}))
            eligible=implementation and not excluded and dated and row['unconditional_scalar_statement'] and row['notice_date']<=target.trade_date
            source_reviews.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,article_code=row['article_code'],
                implementation_title=implementation,proposal_or_opinion_excluded=excluded,unique_current_date_scope=dated,
                eligible_current_source_statement=eligible,native_price_used_to_select_statement=False))
            if eligible:current.append(row)
        # All current statements, including conflicting ones, constrain the
        # decision. A vendor-equality filter must never choose the statement.
        levels=source_levels_at_tick(current);reason=None;status='NO_CURRENT_UNCONDITIONAL_PRIMARY_SCALAR'
        if current:
            try:
                if len(levels)!=1:raise ValueError('Current issuer statements imply different reference ticks')
                native=h.loc[(target.instrument_id,target.trade_date)];previous=h.loc[(target.instrument_id,target.previous_actual_date)]
                if native.qfq_status!='unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:raise ValueError('Target/prior native states differ')
                if native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg:raise ValueError('Native quote was already edited')
                if Decimal(levels[0])!=Decimal(str(native.pre_close)):raise ValueError('Primary reference differs from native quotation')
                for row in current:
                    text=Path(row['text_path'])
                    if digest(text)!=row['source_text_sha256']:raise ValueError('Issuer text changed')
                    paths=[p/'pdf'/f"{row['article_code']}.pdf" for p in roots]
                    if not any(p.is_file() and digest(p)==row['source_original_pdf_sha256'] for p in paths):raise ValueError('Missing unchanged issuer PDF')
                raw=quotes/'quotes'/f'{target.instrument_id}.json';meta=json.loads(raw.with_suffix('.receipt.json').read_text());quote_sha=digest(raw)
                if meta['sha256']!=quote_sha or meta['params']['code']!='cn_'+target.instrument_id[3:]:raise ValueError('Wrong quote identity')
                payload=decode_json(raw.read_bytes());days=[r[0] for r in payload[0]['hq']]
                start=pd.to_datetime(meta['params']['start'],format='%Y%m%d').date().isoformat();end=pd.to_datetime(meta['params']['end'],format='%Y%m%d').date().isoformat()
                if not '2006-01-01'<=start<=min(days)<=max(days)<=end<'2025-01-01':raise ValueError('Quote boundary violated')
                frame,schema=resolve_uniform_sohu_schema(payload,min(days),max(days))
                if len(schema['anchor_dates'])<2:raise ValueError('Insufficient schema controls')
                for day,row in [(target.previous_actual_date,previous),(target.trade_date,native)]:
                    q=frame.loc[frame.trade_date.eq(day)]
                    if len(q)!=1 or not q.reference_consistent.item():raise ValueError('Missing consistent raw dated quote')
                    if any(abs(float(q[k].item())-float(row[k]))>1e-8 for k in ['open','high','low','close']):raise ValueError('Independent OHLC differs')
                q=frame.loc[frame.trade_date.eq(target.trade_date)].iloc[0]
                if abs(q.pre_close-native.pre_close)>1e-8 or abs(q.pct_chg-native.pct_chg)>.05:raise ValueError('Independent raw reference differs')
                anchor=sorted(current,key=lambda r:(r['notice_date'],r['article_code']))[0]
                repairs.append(dict(security_id=native.security_id,instrument_id=target.instrument_id,trade_date=target.trade_date,
                    previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                    old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,quote_sha256=quote_sha,kind='primary_document',
                    proof_mode='unconditional_dated_issuer_reference_level_and_independent_raw_quote',expected_reference=float(levels[0]),
                    notice_date=anchor['notice_date'],article_code=anchor['article_code'],pdf_url=anchor['original_url'],
                    pdf_sha256=anchor['source_original_pdf_sha256'],text_sha256=anchor['source_text_sha256'],
                    effective_dates=target.trade_date,reference_basis='verified_reference_return_proxy',
                    physical_entitlement_certified=False,holder_share_ratio_must_not_be_inferred_from_reference=True,
                    validation_availability='dated_source_metadata_not_original_download_receipt',contemporaneous_download_receipt_proved=False))
                evidence.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,source_reference_ticks=levels,
                    all_controlling_source_articles=sorted({r['article_code'] for r in current}),quote_sha256=quote_sha,quote_schema=schema,
                    source_primary_manifest_sha256=digest(primary/'manifest.json'),actual_cash_or_share_terms_inferred=False))
                status='DATED_PRIMARY_QUOTE_PROXY_CERTIFIED_NATIVE_PRICES_UNCHANGED'
            except (ValueError,KeyError,TypeError) as e:status='PRIMARY_REFERENCE_REQUIRES_SOURCE_REVIEW';reason=str(e)
        decisions.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,status=status,review_reason=reason,
            current_source_reference_ticks=';'.join(levels),current_source_statements=len(current)))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    pd.DataFrame(source_reviews).to_csv(output/'source_scope_reviews.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',connections=len(d),certified=len(repairs),
        statuses=d.status.value_counts().to_dict(),original_prices_changed=False,physical_entitlements_certified=False,formal_trading_admission=False,
        native_price_not_used_to_select_source_statements=True,candidate_history_sha256=history_sha,
        new_fits=0,new_backtests=0,source_code_sha256=digest(Path(__file__)),inventory_sha256=digest(inventory),
        source_primary_manifest_sha256=digest(primary/'manifest.json'),quote_source_manifest_sha256=digest(quotes/'manifest.json')))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Dated primary scalar proxy certificates',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','inventory','primary','quotes','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.inventory,a.primary,a.quotes,a.output)
