"""Recheck admitted issuer point dates without borrowing a later resumption date."""
import argparse
import json
from pathlib import Path
from decimal import Decimal
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_reference_dates import reference_dates_in_window
from index_build.history_primary_levels import source_levels_at_tick
from index_build.sources import digest


def run(packets,primaries,fieldbook,output):
    if output.exists():raise ValueError('Use a fresh bound-date source audit')
    for root in [*packets,*primaries,fieldbook]:validate_files(root)
    sources={digest(p/'manifest.json'):p for p in primaries}
    events=pd.read_json(fieldbook/'event_fields.jsonl',lines=True,convert_dates=False);reviews=[]
    for packet in packets:
        meta=json.loads((packet/'summary.json').read_text());source=sources[meta['source_primary_manifest_sha256']]
        if meta['calendar_fieldbook_manifest_sha256']!=digest(fieldbook/'manifest.json'):raise ValueError('Original source-event book changed')
        all_statements=pd.read_csv(source/'all_explicit_source_statements.csv')
        repairs=pd.read_parquet(packet/'additional_reference_repairs.parquet')
        for row in repairs.itertuples(index=False):
            try:
                current=[];dates=set()
                group=all_statements.loc[all_statements.instrument_id.eq(row.instrument_id)&all_statements.trade_date.eq(row.trade_date)&all_statements.unconditional_scalar_statement]
                for statement in group.to_dict('records'):
                    explicit=statement['source_explicit_effective_date']
                    explicit=explicit if isinstance(explicit,str) else None
                    supported=reference_dates_in_window(json.loads(statement['source_typed_reference_dates_json']),row.previous_actual_date,row.trade_date,explicit)
                    if supported:current.append(statement);dates|=supported
                ticks=source_levels_at_tick(current)
                if len(ticks)!=1 or Decimal(ticks[0])!=Decimal(str(row.new_pre_close)):
                    raise ValueError('No unique unchanged source reference under explicit price dates')
                later=events.loc[events.instrument_id.eq(row.instrument_id)&events.ex_date.gt(max(dates))&events.ex_date.le(row.trade_date)]
                if len(later):raise ValueError('A company event follows the actual dated price point')
                status,reason='SOURCE_DATED_REFERENCE_WINDOW_PASSED',None
            except (ValueError,KeyError,TypeError) as exc:status,reason='REFERENCE_WINDOW_REQUIRES_REVIEW',str(exc)
            reviews.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,source_packet=packet.name,status=status,
                rechecked_dates=';'.join(sorted(dates)),original_recorded_dates=row.source_action_window_dates,review_reason=reason,
                dates_narrowed=dates!=set(row.source_action_window_dates.split(';')),originals_unchanged=True))
    output.mkdir(parents=True);frame=pd.DataFrame(reviews);frame.to_csv(output/'connection_decisions.csv',index=False)
    write(output/'summary.json',dict(scope='rechecked_explicit_source_reference_dates_not_later_resumption_dates',connections=len(frame),
        statuses=frame.status.value_counts().to_dict(),all_passed=frame.status.eq('SOURCE_DATED_REFERENCE_WINDOW_PASSED').all().item(),
        windows_narrowed=int(frame.dates_narrowed.sum()),original_prices_changed=False,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_manifest_hashes={str(p):digest(p/'manifest.json') for p in [*packets,*primaries,fieldbook]}))
    (output/'source_code').mkdir()
    for p in [Path(__file__),Path(__import__('index_build.history_reference_dates',fromlist=['x']).__file__)]:
        (output/'source_code'/p.name).write_bytes(p.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Explicit reference event-window recheck',frame.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet',type=Path,action='append',required=True);p.add_argument('--primary',type=Path,action='append',required=True)
    p.add_argument('--fieldbook',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.packet,a.primary,a.fieldbook,a.output)
