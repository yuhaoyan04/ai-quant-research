"""Reproduce exact-date pre2025 price cross checks using two bounded sources."""
import argparse
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,build_opener,ProxyHandler
from collect_full_history_evidence import capture,write
from index_build.bounded_json import selected_json_value
from index_build.sources import digest


def run(output):
    if output.exists():raise ValueError('Use a fresh price-source archive')
    output.mkdir(parents=True);receipts=[]
    for code,day in [('sh.600898','2010-02-26'),('sh.603737','2016-12-01')]:
        if not '2006-01-01'<=day<'2025-01-01':raise ValueError('Pre2025 quote-source checks only')
        for source in ['sohu','eastmoney']:
            try:
                if source=='sohu':
                    params=dict(code='cn_'+code[3:],start=day.replace('-',''),end=day.replace('-',''),stat=1,order='D',period='d',rt='json')
                    obj,meta=capture(output/f'{code}_sohu.json','https://q.stock.sohu.com/hisHq',params)
                    rows=obj[0].get('hq',[]) if isinstance(obj,list) and len(obj)==1 else []
                    if any(r[0]!=day for r in rows):raise ValueError('Out-of-bound Sohu date')
                else:
                    params=dict(secid='1.'+code[3:],klt='101',fqt='0',beg=day.replace('-',''),end=day.replace('-',''),fields1='f1,f2,f3,f4,f5,f6',fields2='f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61')
                    url='https://push2his.eastmoney.com/api/qt/stock/kline/get?'+urlencode(params)
                    body=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15).read()
                    raw=output/f'{code}_eastmoney.bin';raw.write_bytes(body)
                    rows=selected_json_value(body,['data','klines'])
                    # The selected branch contains CSV strings. Check every date
                    # before splitting or converting any numeric quote fields.
                    if not isinstance(rows,list) or any(not isinstance(r,str) or r[:10]!=day for r in rows):raise ValueError('Out-of-bound Eastmoney date')
                    write(output/f'{code}_eastmoney_selected.json',rows)
                    write(output/f'{code}_eastmoney_receipt.json',dict(url=url,raw_sha256=digest(raw),date=day,selected_rows=len(rows),unselected_metadata_decoded=False))
                receipts.append(dict(instrument_id=code,trade_date=day,source=source,status='CAPTURED' if rows else 'CAPTURED_NO_QUOTE',rows=len(rows)))
            except Exception as e:receipts.append(dict(instrument_id=code,trade_date=day,source=source,status='FAILED',error=type(e).__name__+': '+str(e)[:160]))
    write(output/'source_receipts.json',receipts)
    write(output/'manifest.json',dict(scope='two_pre2025_raw_close_source_checks_only',new_fits=0,new_backtests=0,source_code_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Exact-date price source checks captured; no automatic price override',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.output)
