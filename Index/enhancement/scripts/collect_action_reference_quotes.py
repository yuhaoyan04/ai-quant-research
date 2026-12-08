"""Collect pre-2025 raw quote controls around actual action predecessors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pandas as pd

from collect_full_history_evidence import capture, write
from index_build.history_quality import resolve_uniform_sohu_schema
from index_build.sources import digest
from index_build.history_quote_controls import bounded_eastmoney_quotes


def run(cases, output, provider='sohu'):
    if output.exists():
        raise ValueError('Use a fresh quote archive; retain earlier response versions')
    rows = pd.read_csv(cases)
    if rows.instrument_id.duplicated().any() or not rows.trade_date.lt('2025-01-01').all():
        raise ValueError('Unique pre-2025 security/date cases required')
    output.mkdir(parents=True)
    (output / 'quotes').mkdir()

    def collect(row):
        start = min(pd.Timestamp(row.previous_actual_date) - pd.Timedelta(days=14),
                    pd.Timestamp(row.trade_date) - pd.Timedelta(days=30))
        start = max(start, pd.Timestamp('2006-01-01'))
        params = dict(code='cn_' + row.instrument_id[3:], start=start.strftime('%Y%m%d'),
            end=row.trade_date.replace('-', ''), stat=1, order='D', period='d', rt='json')
        result = dict(instrument_id=row.instrument_id, trade_date=row.trade_date,
            previous_actual_date=row.previous_actual_date, request_start=params['start'], request_end=params['end'])
        try:
            if provider=='sohu':
                raw, receipt = capture(output / 'quotes' / f'{row.instrument_id}.json',
                                      'https://q.stock.sohu.com/hisHq', params)
                frame, schema = resolve_uniform_sohu_schema(raw, start.date().isoformat(), row.trade_date)
            else:
                params=dict(secid=('1.' if row.instrument_id.startswith('sh.') else '0.')+row.instrument_id[3:],
                    klt=101,fqt=0,beg=start.strftime('%Y%m%d'),end=row.trade_date.replace('-',''),lmt=10000,
                    fields1='f1,f2,f3,f4,f5,f6',fields2='f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61')
                raw,receipt=capture(output/'quotes'/f'{row.instrument_id}.json','https://push2his.eastmoney.com/api/qt/stock/kline/get',params)
                frame,schema=bounded_eastmoney_quotes(raw,row.instrument_id,start.date().isoformat(),row.trade_date)
            dates = set(frame.trade_date)
            if not {row.previous_actual_date, row.trade_date} <= dates or schema['anchors'] < 2:
                raise ValueError('Missing predecessor/target or schema controls')
            result.update(status='CAPTURED', rows=len(frame), schema_anchors=schema['anchors'], sha256=receipt['sha256'])
        except Exception as exc:
            result.update(status='REQUIRES_REVIEW', error=repr(exc))
        time.sleep(.3)
        return result

    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(collect, rows.itertuples(index=False)):
            results.append(row)
            if len(results) % 20 == 0:
                print('Historical raw quote controls', len(results), '/', len(rows), flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(output / 'quote_receipts.csv', index=False)
    write(output / 'summary.json', dict(scope='pre2025_action_reference_raw_quote_controls_only',
        planned=len(rows), statuses=frame.status.value_counts().to_dict(), source_inventory_sha256=digest(cases),
        source_code_sha256=digest(Path(__file__)), native_quotes_not_used_to_choose_source_schema=True,
        quote_provider=provider,
        new_fits=0, new_backtests=0, strategy_test_state='SEALED'))
    write(output / 'manifest.json', dict(files={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Raw quote control archive', frame.status.value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--provider',choices=['sohu','eastmoney'],default='sohu')
    args = parser.parse_args()
    run(args.cases, args.output,args.provider)
