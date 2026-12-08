"""Archive official historical bonus-date metadata; do not infer holder terms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, build_opener, ProxyHandler
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest

PAGE='https://www.sse.com.cn/market/stockdata/dividends/bonus/index_his.shtml'
SCRIPT='https://www.sse.com.cn/xhtml/home/public/querySearch/search2W.js'
ENDPOINT='https://query.sse.com.cn/commonQuery.do'
SQL='COMMON_SSE_GP_SJTJ_FHSG_SG_L_NEW'


def run(cases,output):
    if output.exists():raise ValueError('Use fresh official metadata archive')
    f=pd.read_csv(cases)
    if not f.trade_date.lt('2025-01-01').all():raise ValueError('Pre-2025 company metadata only')
    selected=f.loc[f.instrument_id.str.startswith('sh.')].copy();selected['year']=selected.trade_date.str[:4]
    jobs=selected[['instrument_id','year']].drop_duplicates().to_dict('records')
    output.mkdir(parents=True);(output/'raw').mkdir();(output/'source_code').mkdir()
    opener=build_opener(ProxyHandler({}));source_files=[]
    for name,url in [('source_page.html',PAGE),('query_source.js',SCRIPT)]:
        data=opener.open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
        (output/name).write_bytes(data);source_files.append(dict(url=url,sha256=digest(output/name)))
    if SQL not in (output/'query_source.js').read_text():raise ValueError('Official source no longer documents this historical query')
    def one(job):
        code=job['instrument_id'][3:];year=job['year'];params=dict(sqlId=SQL,isPagination='false',year1=year,year2=year,company_code=code)
        url=ENDPOINT+'?'+urlencode(params);record=dict(**job,url=url,params=params,retrieved_at=datetime.now(timezone.utc).isoformat())
        try:
            r=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0','Referer':PAGE}),timeout=25)
            body=r.read();path=output/'raw'/(code+'_'+year+'.json');path.write_bytes(body);obj=json.loads(body)
            rows=obj.get('result')
            if not isinstance(rows,list) or obj.get('sqlId')!=SQL or obj.get('actionErrors') or obj.get('fieldErrors'):
                raise ValueError('Not a successful documented SSE query')
            for row in rows:
                if row.get('SECURITY_CODE_A')!=code or row.get('COMPANY_CODE')!=code:raise ValueError('Company filter not respected')
                if any(str(row.get(k,''))[:4]!=year for k in ['RECORD_DATE_A','EX_RIGHT_DATE_A','TRADE_DATE_A']):
                    raise ValueError('Historical date-year filter not respected')
            record.update(status='CAPTURED',rows=len(rows),sha256=digest(path),http_status=r.status,raw_file=str(path))
        except Exception as exc:record.update(status='FAILED',error=type(exc).__name__+': '+str(exc)[:240])
        return record
    with ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(one,jobs))
    write(output/'query_receipts.json',receipts)
    write(output/'summary.json',dict(scope='official_historical_bonus_metadata_not_holder_or_price_certificate',queries=len(jobs),
        statuses=pd.Series([r['status'] for r in receipts]).value_counts().to_dict(),source_specification=source_files,
        all_original_rows_including_duplicates_retained=True,blank_cash_not_converted_to_zero=True,
        official_bonus_ratio_not_automatically_holder_entitlement=True,contemporaneous_download_receipt_proved=False,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',input_case_inventory_sha256=digest(cases)))
    (output/'source_code'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Official SSE historical bonus queries',pd.Series([r['status'] for r in receipts]).value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.cases,a.output)
