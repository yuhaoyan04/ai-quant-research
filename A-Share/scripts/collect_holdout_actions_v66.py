"""Public implementation terms only; no prices or forward-return columns."""
import json,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import pandas as pd,requests
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json
FIELDS=['SECURITY_CODE','SECUCODE','EX_DIVIDEND_DATE','EQUITY_RECORD_DATE','PLAN_NOTICE_DATE','NOTICE_DATE','BONUS_RATIO','IT_RATIO','PRETAX_BONUS_RMB','ASSIGN_PROGRESS','IMPL_PLAN_PROFILE']
P=ROOT/'data/processed/a_share_final_holdout_v66/sources/actions'
URL='https://datacenter-web.eastmoney.com/api/data/v1/get'


def main():
    P.mkdir(parents=True,exist_ok=True)
    records=[];files={};count=None;pages=1;n=1
    while n<=pages:
        path=P/f'page_{n:03}.json'
        if path.exists():o=json.loads(path.read_text())
        else:
            params=dict(reportName='RPT_SHAREBONUS_DET',columns=','.join(FIELDS),quoteColumns='',source='WEB',client='WEB',
                sortColumns='EX_DIVIDEND_DATE,SECURITY_CODE',sortTypes='1,1',pageSize=500,pageNumber=n,
                filter="(EX_DIVIDEND_DATE>='2025-01-01')(EX_DIVIDEND_DATE<='2026-11-25')")
            for attempt in range(4):
                try:
                    time.sleep(1+attempt);r=requests.get(URL,params=params,timeout=30);r.raise_for_status();o=r.json()
                    assert o.get('success') and o.get('result');break
                except Exception:
                    if attempt==3:raise
            write_json(path,o)
        pages=o['result']['pages'];count=o['result']['count']
        for row in o['result']['data']:
            assert set(row)<=set(FIELDS) and '2025-01-01'<=row['EX_DIVIDEND_DATE'][:10]<='2026-11-25'
            records.append(row)
        files[str(path.relative_to(ROOT))]=digest(path);print('Actionmetadata',n,'/',pages,flush=True);n+=1
    assert len(records)==count
    f=pd.DataFrame(records);f=f.loc[f.SECUCODE.str.endswith(('.SH','.SZ'))].copy()
    f['instrument_id']=f.SECUCODE.str[-2:].str.lower()+'.'+f.SECURITY_CODE
    f.to_parquet(P/'implemented_actions.parquet',index=False)
    freeze_plan(P/'manifest.json',dict(fields=FIELDS,rows=len(f),downloaded_rows=count,files=files,
        table_sha256=digest(P/'implemented_actions.parquet'),source_sha256=digest(__file__),holdout_accessed=True,
        price_or_forward_return_columns_requested=False))


if __name__=='__main__':main()
