"""Compare every unknown-reference predecessor/target with named raw Sina OHLC."""
import argparse
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(candidate,inventory,quotes,output):
    if output.exists():raise ValueError('Use a fresh independent raw OHLC audit')
    validate_files(inventory.parent);validate_files(quotes)
    sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=sha:
        raise ValueError('Original action inventory belongs to another candidate')
    cases=pd.read_csv(inventory);dates=set(cases.trade_date)|set(cases.previous_actual_date)
    if min(dates)<'2006-01-01' or max(dates)>='2025-01-01':raise ValueError('Historical market QA only')
    h=pd.read_parquet(candidate/'history.parquet',columns=['instrument_id','trade_date','open','high','low','close'],
        filters=[('instrument_id','in',cases.instrument_id.unique().tolist()),('trade_date','in',[pd.Timestamp(v) for v in dates])])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    receipts={r['instrument_id']:r for r in json.loads((quotes/'quote_receipts.json').read_text())};rows=[]
    for code,group in cases.groupby('instrument_id'):
        receipt=receipts[code];path=quotes/'quotes'/(code+'.csv')
        if receipt['status']!='CAPTURED_RAW_CONTROLS_NOT_YET_ADMITTED' or digest(path)!=receipt['quote_sha256']:
            raise ValueError('Independent raw control source changed or is unavailable')
        raw=pd.read_csv(path).set_index('trade_date')
        for case in group.itertuples(index=False):
            for role,day in [('previous_actual',case.previous_actual_date),('target',case.trade_date)]:
                native=h.loc[(code,day)]
                if day not in raw.index:
                    rows.append(dict(instrument_id=code,connection_date=case.trade_date,bar_role=role,trade_date=day,status='SOURCE_DATE_MISSING'));continue
                source=raw.loc[day]
                for name in ['open','high','low','close']:
                    delta=float(source[name])-float(native[name])
                    rows.append(dict(instrument_id=code,connection_date=case.trade_date,bar_role=role,trade_date=day,column=name,
                        native_value=native[name],independent_value=source[name],difference=delta,
                        status='EXACT' if abs(delta)<=1e-8 else 'SOURCE_DISAGREES',source_quote_sha256=receipt['quote_sha256']))
    output.mkdir(parents=True);frame=pd.DataFrame(rows)
    frame.to_csv(output/'raw_ohlc_comparisons.csv',index=False);frame.loc[~frame.status.eq('EXACT')].to_csv(output/'differences_requiring_review.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_raw_predecessor_and_target_OHLC_independent_crosscheck',connections=len(cases),
        bar_field_comparisons=len(frame),statuses=frame.status.value_counts().to_dict(),original_prices_changed=False,
        candidate_history_sha256=sha,inventory_sha256=digest(inventory),source_manifest_sha256=digest(quotes/'manifest.json'),
        new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED',source_code_sha256=digest(Path(__file__))))
    (output/'source_code').mkdir();(output/'source_code'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Independent raw Sina OHLC',frame.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','inventory','quotes','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.inventory,a.quotes,a.output)
