"""Capture pre-2025 dividend calendars; project no other company-page fields."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import threading
import time
from urllib.request import Request,urlopen
import pandas as pd
from collect_action_distribution_records import digest,write
from index_build.bounded_json import bounded_historical_rows
from index_build.history_calendar_html import sina_dividend_calendar

LOCK=threading.Lock();LAST=[0.]
PARSER=Path(__import__('index_build.history_calendar_html',fromlist=['x']).__file__)


def run(inventory,output):
    if output.exists():raise ValueError('Use a fresh historical calendar archive')
    f=pd.read_csv(inventory);start=f.previous_actual_date.min();end=f.trade_date.max()
    bounded_historical_rows('{"rows":[]}',['rows'],start,end)
    codes=sorted(f.instrument_id.unique());output.mkdir(parents=True)
    for name in ['original/sina_calendar','projected/sina_calendar','source_code']:(output/name).mkdir(parents=True)
    for path in [Path(__file__),PARSER]:(output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'plan.json',dict(scope='pre2025_company_dividend_metadata_only',start=start,end=end,instruments=codes,
        inventory_sha256=digest(inventory),source_code_sha256=digest(Path(__file__)),parser_sha256=digest(PARSER),
        no_other_company_page_tables_projected=True,strategy_test_state='SEALED'))
    def one(code):
        url=f'https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code[3:]}.phtml'
        errors=[]
        for attempt in range(1,3):
            try:
                with LOCK:
                    time.sleep(max(0,LAST[0]+.5-time.monotonic()));LAST[0]=time.monotonic()
                response=urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25)
                body=response.read();raw=output/'original/sina_calendar'/f'{code}-attempt{attempt}.html';raw.write_bytes(body)
                match=re.search(rb'charset\s*=\s*["\']?([\w-]+)',body[:6000],flags=re.I)
                encoding=match[1].decode('ascii').lower() if match else response.headers.get_content_charset() or 'gb18030'
                if encoding in ['gbk','gb2312']:encoding='gb18030'
                facts=sina_dividend_calendar(body.decode(encoding),code[3:])
                records=[r for r in facts['records'] if r['ex_date'] and start<=r['ex_date']<=end]
                write(output/'projected/sina_calendar'/f'{code}.json',dict(source=url,code=code,records=records,
                    original_sha256=digest(raw),snapshot_is_not_historical_receipt=True,
                    original_source_file=str(raw.relative_to(output)),issuer_title_code_verified=True,
                    table_cash_units='CNY per 10 original shares before tax',cash_payment_not_inferred_from_stock_listing=True))
                return dict(instrument_id=code,source_kind='sina',status='CAPTURED',document_url=url,
                    original_sha256=digest(raw),records=len(records),all_implemented_source_records=len(facts['records']),
                    source_encoding=encoding,nonimplemented_rows_excluded=facts['nonimplemented_rows_excluded'],
                    failed_attempts_json=json.dumps(errors),empty_response_not_zero_distribution_proof=True)
            except Exception as e:
                error=dict(attempt=attempt,error=type(e).__name__+': '+str(e)[:180]);errors.append(error)
                write(output/'original/sina_calendar'/f'{code}-attempt{attempt}-failure.json',dict(document_url=url,**error))
        return dict(instrument_id=code,source_kind='sina',status='FAILED',failed_attempts_json=json.dumps(errors),empty_response_not_zero_distribution_proof=True)
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,row in enumerate(pool.map(one,codes),1):
            rows.append(row)
            if i%25==0 or i==len(codes):print('Historical Sina company calendars',i,'/',len(codes),flush=True)
    d=pd.DataFrame(rows);d.to_csv(output/'receipts.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_company_dividend_metadata_only',targets=len(codes),statuses=d.status.value_counts().to_dict(),
        records=int(d.get('records',pd.Series(dtype=int)).sum()),source_code_sha256=digest(Path(__file__)),parser_sha256=digest(PARSER),
        stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['inventory','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.inventory,a.output)
