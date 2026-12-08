"""Compare retrospective SSE ex-prices without treating them as holder shares."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_yearbooks import parse_sse_bonus_reference_table
from index_build.history_distributions import compose_distribution_fields
from index_build.sources import digest


def run(source,inventory,fieldbook,primary,output,source_id='sse-2007'):
    if output.exists():raise ValueError('Use fresh SSE ex-price evidence')
    for root in [source,fieldbook,primary]:validate_files(root)
    keys=pd.read_csv(inventory,float_precision='round_trip')
    receipt=pd.read_csv(source/'document_receipts.csv').set_index('source_id').loc[source_id]
    text=source/'text'/f'{source_id}.txt';pdf=source/'pdf'/f'{source_id}.pdf'
    if receipt.status!='CAPTURED' or digest(text)!=receipt.text_sha256 or digest(pdf)!=receipt.pdf_sha256:raise ValueError('Changed official SSE original')
    table=pd.DataFrame(parse_sse_bonus_reference_table(text.read_text(),int(receipt.statistical_year)))
    events=pd.read_json(fieldbook/'event_fields.jsonl',lines=True,convert_dates=False)
    observations=pd.read_json(fieldbook/'source_observations.jsonl',lines=True,convert_dates=False)
    other=pd.read_csv(primary/'connection_decisions.csv').set_index(['instrument_id','trade_date'])
    output.mkdir(parents=True);table.to_csv(output/'all_primary_reference_rows.csv',index=False)
    decisions=[];matched=[]
    for target in keys.itertuples(index=False):
        rows=table.loc[table.instrument_id.eq(target.instrument_id)&table.source_dates_valid&
            table.ex_date.gt(target.previous_actual_date)&table.ex_date.le(target.trade_date)&
            table.registration_date.lt(table.ex_date)&table.share_listing_date.ge(table.ex_date)].sort_values('ex_date')
        record=dict(instrument_id=target.instrument_id,trade_date=target.trade_date,source_rows=len(rows),
            original_prices_changed=False,actual_holder_shares_inferred=False,full_physical_account_admission=False)
        status='NO_UNIQUE_DATED_SSE_BONUS_REFERENCE';reason=None
        if len(rows) and not rows.ex_date.duplicated().any():
            row=rows.iloc[-1];status='SSE_REFERENCE_REQUIRES_REVIEW'
            baseline=target.previous_actual_close;boundary=target.previous_actual_date;ordinary_count=0;date_aliases=0;last_pre_base=None
            try:
                for official in rows.itertuples(index=False):
                    current=events.loc[events.instrument_id.eq(target.instrument_id)&events.ex_date.gt(boundary)&events.ex_date.lt(official.ex_date)]
                    if len(current):
                        if not current.complete_dated_fields.all():raise ValueError('Intervening action fields incomplete')
                        baseline=compose_distribution_fields(baseline,current.to_dict('records'))['theoretical_reference']
                    ordinary_count+=len(current)
                    if abs(baseline-float(official.printed_close_price))>1e-8:raise ValueError('Printed pre-event base differs; more intervening action evidence needed')
                    last_pre_base=baseline
                    baseline=float(official.printed_ex_price);boundary=official.ex_date
                later=events.loc[events.instrument_id.eq(target.instrument_id)&events.ex_date.gt(boundary)&events.ex_date.le(target.trade_date)]
                for after in later.itertuples(index=False):
                    aliases=observations.loc[observations.instrument_id.eq(target.instrument_id)&observations.ex_date.eq(after.ex_date)]
                    # CNINFO sometimes dates the same reform at the new-stock
                    # listing day. Require a matching registration date and a
                    # typed nonordinary leg; never discard another cash event.
                    same_event=(after.status=='NONORDINARY_HOLDER_ALLOCATION_REQUIRES_REVIEW' and
                        after.ex_date==row.share_listing_date and len(aliases)>0 and
                        aliases.source_kind.eq('cninfo').all() and aliases.registration_date.eq(row.registration_date).all() and
                        aliases.leg_type.fillna('').str.contains('股改|重整',regex=True).all())
                    if not same_event:raise ValueError('Another action follows the last official yearbook reference')
                    for alias in aliases.itertuples(index=False):
                        if digest(Path(alias.source_file))!=alias.source_file_sha256:raise ValueError('Calendar date-alias source changed')
                    date_aliases+=len(aliases)
                if Decimal(str(target.quoted_pre_close))!=Decimal(str(row.printed_ex_price)):raise ValueError('SSE ex-price differs from native reference')
                issuer=other.loc[(target.instrument_id,target.trade_date)]
                if issuer.status in ['DATED_PRIMARY_LEVEL_DIFFERS_FROM_NATIVE_REQUIRES_REVIEW','MULTIPLE_DATED_PRIMARY_LEVELS_REQUIRE_VERSION_REVIEW']:
                    raise ValueError('Conflicting issuer reference remains; source roles or versions unresolved')
                status='OFFICIAL_YEARBOOK_REFERENCE_MATCHES_NATIVE'
            except ValueError as e:reason=str(e)
            matched.append(dict(**row.to_dict(),trade_date=target.trade_date,
                previous_actual_date=target.previous_actual_date,previous_actual_close=target.previous_actual_close,
                intervening_complete_ordinary_events=ordinary_count,independently_composed_pre_event_base=last_pre_base,
                independently_composed_terminal_reference=baseline,nonordinary_listing_date_alias_observations=date_aliases,
                official_reference_chain_rows=len(rows),official_reference_chain_json=json.dumps(rows.to_dict('records'),ensure_ascii=False),
                source_pdf_sha256=receipt.pdf_sha256,source_text_sha256=receipt.text_sha256,
                source_url=receipt.url,source_publication_year=int(receipt.statistical_year)+1,
                source_is_retrospective_not_order_time_receipt=True))
            record.update(printed_ex_price=row.printed_ex_price,printed_close_price=row.printed_close_price,
                intervening_complete_ordinary_events=ordinary_count)
        record.update(status=status,review_reason=reason);decisions.append(record)
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False);pd.DataFrame(matched).to_csv(output/'matched_primary_rows.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_official_ex_price_reference_only_not_holder_entitlement',connections=len(d),
        statuses=d.status.value_counts().to_dict(),official_source_rows=len(table),original_prices_changed=False,
        actual_holder_shares_inferred=False,full_physical_account_admission=False,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_pdf_sha256=receipt.pdf_sha256,source_text_sha256=receipt.text_sha256,inventory_sha256=digest(inventory),
        source_id=source_id,source_publication_year=int(receipt.statistical_year)+1,
        source_manifests={str(p):digest(p/'manifest.json') for p in [source,fieldbook,primary]},
        source_code_sha256=digest(Path(__file__)),parser_sha256=digest(Path(__import__('index_build.history_yearbooks',fromlist=['x']).__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('SSE retrospective ex-price evidence',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','inventory','fieldbook','primary','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--source-id',default='sse-2007')
    a=p.parse_args();run(a.source,a.inventory,a.fieldbook,a.primary,a.output,a.source_id)
