"""Capture missing public CNINFO company calendars under isolated QA permission."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import threading
import time
import pandas as pd
from collect_action_distribution_records import digest,write
from index_build.bounded_json import authorized_quality_historical_rows,bounded_historical_rows

LOCAL=threading.local();LOCK=threading.Lock();LAST=[0.0]
FIELDS=['F006D','F044V','F011N','F010N','F012N','F018D','F020D','F023D','F025D','F007V','F001V']


def run(existing,authorization,output,inventory=None):
    if output.exists():raise ValueError('Use a fresh calendar source')
    if (existing is None)==(inventory is None):raise ValueError('Choose either an existing missing-source inventory or explicit action keys')
    a=json.loads(authorization.read_text())
    start='2025-01-01';end='2026-11-25'
    if inventory:
        keys=pd.read_csv(inventory);targets=keys.instrument_id.unique()
        start=keys.previous_actual_date.min();end=keys.trade_date.max()
    else:
        receipts=pd.read_csv(existing/'receipts.csv')
        targets=receipts.loc[receipts.source_kind.eq('cninfo')&receipts.status.ne('CAPTURED'),'instrument_id'].unique()
    if end<'2025-01-01':bounded_historical_rows('{"rows":[]}',['rows'],start,end)
    else:authorized_quality_historical_rows('{"rows":[]}',['rows'],start,end,a)
    output.mkdir(parents=True)
    for name in ['original/cninfo','projected/cninfo']:(output/name).mkdir(parents=True)
    write(output/'plan.json',dict(scope='company_calendars_only_no_stock_returns',targets=sorted(targets),start=start,end=end,
        existing_source_manifest_sha256=digest(existing/'manifest.json') if existing else None,
        explicit_action_inventory_sha256=digest(inventory) if inventory else None,authorization_sha256=digest(authorization),
        source_code_sha256=digest(Path(__file__)),missing_responses_not_no_action_proof=True))
    def one(code):
        from akshare.stock.stock_dividend_cninfo import _get_file_content_ths
        from py_mini_racer import MiniRacer
        import requests
        if not hasattr(LOCAL,'http'):
            LOCAL.http=requests.Session();LOCAL.http.trust_env=False
            LOCAL.js=MiniRacer();LOCAL.js.eval(_get_file_content_ths('cninfo.js'))
        url='https://webapi.cninfo.com.cn/api/sysapi/p_sysapi1139';error=None
        for attempt in range(3):
            try:
                with LOCK:
                    time.sleep(max(0,LAST[0]+.6-time.monotonic()));LAST[0]=time.monotonic()
                response=LOCAL.http.post(url,params={'scode':code[3:]},headers={'Accept-Enckey':LOCAL.js.call('getResCode1'),
                    'Referer':'https://webapi.cninfo.com.cn/','User-Agent':'Mozilla/5.0'},timeout=25)
                response.raise_for_status();o=response.json()
                if 'records' not in o:raise ValueError('No company calendar records branch')
                if any(int(o.get(k) or 0)>len(o['records']) for k in ['count','total']):raise ValueError('Truncated company calendar')
                original=output/'original/cninfo'/f'{code}.json';original.write_bytes(response.content)
                records=[{k:r.get(k) for k in FIELDS} for r in o['records'] if start<=str(r.get('F020D') or '')[:10]<=end]
                write(output/'projected/cninfo'/f'{code}.json',dict(source=url,code=code,records=records,original_sha256=digest(original),
                    snapshot_is_not_historical_receipt=True,requested_security_code=code[3:],source_identity_is_query_bound=True,
                    source_semantics='F023D=cash pay; F025D=share credit, never listing'))
                return dict(instrument_id=code,source_kind='cninfo',status='CAPTURED',records=len(records),original_sha256=digest(original))
            except Exception as e:error=type(e).__name__+': '+str(e)[:150]
        return dict(instrument_id=code,source_kind='cninfo',status='FAILED',error=error)
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,r in enumerate(pool.map(one,sorted(targets)),1):
            rows.append(r)
            if i%25==0 or i==len(targets):print('Missing company calendars',i,'/',len(targets),flush=True)
    f=pd.DataFrame(rows);f.to_csv(output/'receipts.csv',index=False)
    write(output/'summary.json',dict(targets=len(targets),statuses=f.status.value_counts().to_dict(),records=int(f.get('records',pd.Series(dtype=int)).sum()),
        captured_at=datetime.now(timezone.utc).isoformat(),factor_or_label_columns_decoded=0,strategy_returns_computed=0,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--existing',type=Path);p.add_argument('--inventory',type=Path)
    a=p.parse_args();run(a.existing,a.authorization,a.output,a.inventory)
