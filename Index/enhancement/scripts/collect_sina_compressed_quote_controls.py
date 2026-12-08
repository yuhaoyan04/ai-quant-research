"""Archive raw Sina K-line controls, projecting pre-2025 OHLCV in the decoder.

Run in the separately locked source environment (AKShare/MiniRacer). Compressed
source files can contain authorized 2025-2026 market data. No reserved prices,
factors, labels or strategy outcomes are exported by this collector.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, build_opener, ProxyHandler

import pandas as pd
from akshare.stock.cons import hk_js_decode
import py_mini_racer
from index_build.bounded_json import authorized_quality_historical_rows


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


PROJECTOR = '''function historicalRawControls(encoded, first, last, authorizedEnd) {
    const a=d(encoded), selected=[], fields=new Set(); let reserved=0;
    for (const row of a) {
        const day=new Date(row.date).toISOString().slice(0,10);
        if(day>=authorizedEnd) throw Error('Source exceeds authorized market dates');
        if(day>='2025-01-01') reserved++;
        if(day<first || day>last) continue;
        Object.keys(row).forEach(k=>fields.add(k));
        selected.push({trade_date:day,open:row.open,high:row.high,low:row.low,close:row.close,
            volume:row.volume,amount:row.amount,source_prevclose:row.prevclose});
    }
    return {rows:selected,source_rows_decoded_in_isolated_JS:a.length,
        reserved_market_rows_decoded_in_isolated_JS:reserved,
        source_first:a.length?a[0].date:null,source_last:a.length?a[a.length-1].date:null,
        source_keys:Array.from(fields)};
}'''


def run(inventory, authorization, output, captured=None):
    if output.exists():raise ValueError('Use a fresh compressed quote source archive')
    permission=json.loads(authorization.read_text())
    authorized_quality_historical_rows('{"rows":[]}', ['rows'], '2025-01-01', '2026-12-31', permission)
    cases=pd.read_csv(inventory)
    captured_receipts={}
    if captured:
        manifest=json.loads((captured/'manifest.json').read_text())
        for name,sha in manifest['files'].items():
            if digest(captured/name)!=sha:raise ValueError('Captured compressed source changed')
        captured_receipts={r['instrument_id']:r for r in json.loads((captured/'quote_receipts.json').read_text())}
    if cases.duplicated(['instrument_id','trade_date']).any() or not cases.previous_actual_date.lt(cases.trade_date).all() or not cases.trade_date.lt('2025-01-01').all():
        raise ValueError('Only unique pre-2025 unknown-reference controls may be exported')
    output.mkdir(parents=True)
    for n in ['original','quotes','source_code']:(output/n).mkdir()
    (output/'source_code/sina_decoder.js').write_text(hk_js_decode)
    (output/'source_code/historical_projector.js').write_text(PROJECTOR)
    (output/'source_code'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    jobs=[(code,max('2006-01-01',str(rows.previous_actual_date.min())),str(rows.trade_date.max()))
          for code,rows in cases.groupby('instrument_id')]
    def one(job):
        code,start,end=job;symbol=code.replace('.','');url=f'https://finance.sina.com.cn/realstock/company/{symbol}/hisdata_klc2/klc_kl.js'
        result=dict(instrument_id=code,request_start=start,request_end=end,url=url)
        try:
            prior=captured_receipts.get(code,{})
            if captured and prior.get('http_status')==200 and prior.get('url')==url and prior.get('final_url')==url:
                original=captured/'original'/(code+'.js')
                if digest(original)!=prior['original_sha256']:raise ValueError('Captured original SHA changed')
                raw=original.read_bytes();status,final_url=200,url
                result.update(captured_source_root=str(captured),captured_source_manifest_sha256=digest(captured/'manifest.json'))
            else:
                response=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0','Referer':'https://finance.sina.com.cn/'}),timeout=25)
                raw=response.read();status,final_url=response.status,response.url
            path=output/'original'/(code+'.js');path.write_bytes(raw)
            result.update(http_status=status,final_url=final_url,original_sha256=digest(path))
            if status!=200 or final_url!=url:raise ValueError('No direct original response')
            match=re.fullmatch(r'\s*var KLC_(?:K2|KL)_'+re.escape(symbol)+r'="([^"\r\n]+)";?\s*(?:/\*[\s\S]*\*/)?\s*',raw.decode('ascii'))
            if not match:raise ValueError('Wrong named raw source identity/schema')
            js=py_mini_racer.MiniRacer()
            js.eval(hk_js_decode);js.eval(PROJECTOR)
            decoded=js.call('historicalRawControls',match[1],start,end,permission['end_exclusive'])
            del js
            frame=pd.DataFrame(decoded.pop('rows'));result.update(decoded)
            if frame.empty or frame.trade_date.duplicated().any() or not frame.trade_date.between(start,end).all():
                raise ValueError('Missing, duplicate or out-of-bound historical controls')
            for name in ['open','high','low','close']:frame[name]=pd.to_numeric(frame[name],errors='raise')
            if not (frame.low.gt(0)&frame.low.le(frame.open)&frame.low.le(frame.close)&frame.high.ge(frame.open)&frame.high.ge(frame.close)).all():
                raise ValueError('Raw named OHLC fail range checks')
            quote=output/'quotes'/(code+'.csv');frame.to_csv(quote,index=False)
            needed=set(cases.loc[cases.instrument_id.eq(code),'trade_date'])|set(cases.loc[cases.instrument_id.eq(code),'previous_actual_date'])
            result.update(status='CAPTURED_RAW_CONTROLS_NOT_YET_ADMITTED',rows=len(frame),quote_sha256=digest(quote),
                missing_required_dates=sorted(needed-set(frame.trade_date)),documented_named_fields_only=True)
        except Exception as exc:result.update(status='REQUIRES_REVIEW',error=type(exc).__name__+': '+str(exc)[:220])
        return result
    with ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(one,jobs))
    (output/'quote_receipts.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2)+'\n')
    summary=dict(scope='isolated_compressed_market_QA_pre2025_controls_only',instruments=len(jobs),
        statuses=pd.Series([r['status'] for r in receipts]).value_counts().to_dict(),
        authorization_sha256=digest(authorization),inventory_sha256=digest(inventory),
        original_source_contains_authorized_reserved_market_data=True,reserved_market_prices_exported=0,
        factor_or_label_columns_decoded=0,strategy_outcomes_evaluated=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (output/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}),indent=2)+'\n')
    print('Sina raw historical controls',summary['statuses'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['inventory','authorization','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--captured-source',type=Path)
    a=p.parse_args();run(a.inventory,a.authorization,a.output,a.captured_source)
