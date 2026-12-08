"""Verify terminal native status changes against raw official exchange registers."""
import argparse
import json
from pathlib import Path
import pandas as pd
from index_build.sources import digest
from index_paths import WORKSPACE
from collect_full_history_evidence import write
from audit_full_history import validate_files


def run(audit,output):
    if output.exists():raise ValueError('Use fresh exchange terminal certificates')
    validate_files(audit);output.mkdir(parents=True)
    root=WORKSPACE/'Index/replication/data/security_reference'
    sse=root/'sse_delisted_20261127.json';szse=root/'szse_delisted_20261127.xlsx';combined=root/'exchange_delistings_20261127.csv'
    payload=json.loads(sse.read_text());records={}
    for row in payload['result']:
        code=row['A_STOCK_CODE'];day=str(row.get('DELIST_DATE',''))
        if not day or len(day)!=8:continue
        records['sh.'+code]=(pd.Timestamp(day).strftime('%Y-%m-%d'),sse.name,digest(sse),'https://www.sse.com.cn/assortment/stock/list/delisting/')
    for row in pd.read_excel(szse,dtype=str).to_dict('records'):
        code=str(row['证券代码']).zfill(6);day=str(row['终止上市日期'])[:10]
        records['sz.'+code]=(day,szse.name,digest(szse),'https://www.szse.cn/market/stock/suspend/index.html')
    inventory=pd.read_csv(combined).set_index('instrument_id');decisions=pd.read_csv(audit/'transition_decisions.csv');certificates=[]
    for row in decisions.loc[decisions.status.ne('CONTEMPORANEOUSLY_CORROBORATED')&decisions.native_is_st.eq(0)].itertuples(index=False):
        if row.instrument_id not in records:continue
        day,name,sha,url=records[row.instrument_id]
        if day!=row.trade_date:continue
        if row.instrument_id not in inventory.index or inventory.loc[row.instrument_id,'delisting_date']!=day:raise ValueError('Derived register disagrees with original exchange data')
        certificates.append(dict(instrument_id=row.instrument_id,trade_date=day,is_st=0,is_listed=False,listing_state='DELISTED',
            source_record_file=name,source_record_sha256=sha,source_url=url,
            evidence_grade='official_exchange_historical_register_retrospective',original_pit_receipt_proved=False,
            is_st_zero_does_not_mean_normal_tradable_stock=True))
    f=pd.DataFrame(certificates);f.to_csv(output/'terminal_status_certificates.csv',index=False)
    write(output/'summary.json',dict(certified_terminal_changes=len(f),source_sha256={p.name:digest(p) for p in [sse,szse,combined]},
        terminal_st_zero_is_not_normal_listing=True,original_pit_receipt_proved=False,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Official exchange terminal status certificates',len(f),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.output)
