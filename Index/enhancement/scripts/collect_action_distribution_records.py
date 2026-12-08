"""Archive dated distribution terms, retaining cash-payment and share-listing dates.

Company-action records only. An empty response never certifies a zero dividend.
Run in the existing A-Share environment, which supplies the BaoStock SDK.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import hashlib
import json
from pathlib import Path
import pandas as pd
from index_build.bounded_json import authorized_quality_historical_rows

BS=None


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def connect():
    global BS
    import baostock
    BS=baostock
    response=BS.login()
    if response.error_code!='0':raise RuntimeError('Anonymous action-source login failed: '+response.error_msg)


def one(job):
    code,year,root=job;path=Path(root)/'records'/f'{code}_{year}.json'
    if path.exists():return json.loads(path.read_text())
    try:
        result=BS.query_dividend_data(code=code,year=str(year),yearType='operate');rows=[]
        while result.error_code=='0' and result.next():rows.append(result.get_row_data())
        record=dict(instrument_id=code,year=year,fields=result.fields,rows=rows,
            error_code=result.error_code,error_msg=result.error_msg,
            status='CAPTURED' if result.error_code=='0' and rows else 'CAPTURED_EMPTY_NOT_NO_ACTION_CERTIFICATE' if result.error_code=='0' else 'FAILED',
            source='BaoStock query_dividend_data(yearType=operate)',
            original_pit_receipt_proved=False,shareholder_entitlement_admission=False)
    except Exception as e:record=dict(instrument_id=code,year=year,status='FAILED',error=type(e).__name__+': '+str(e)[:180])
    write(path,record);return record


def run(inventory,authorization,output,workers,extra):
    if (output/'manifest.json').exists():raise ValueError('Action source version already frozen')
    f=pd.read_csv(inventory);f['year']=f.trade_date.str[:4].astype(int)
    a=json.loads(authorization.read_text());start=f.trade_date.min();end=f.trade_date.max()
    authorized_quality_historical_rows('{"rows":[]}',['rows'],start,end,a)
    frames=[f]
    if extra:
        e=pd.read_csv(extra);e['year']=e.trade_date.str[:4].astype(int)
        if not e.trade_date.lt('2025-01-01').all():raise ValueError('Extra inventory is limited to pre2025 repairs')
        frames.append(e)
    targets=pd.concat(frames).loc[lambda p:~p.instrument_id.str.startswith('bj.')][['instrument_id','year']].drop_duplicates().sort_values(['instrument_id','year'])
    output.mkdir(parents=True,exist_ok=True);(output/'records').mkdir(exist_ok=True)
    plan=dict(scope='authorized_company_action_terms_only',jobs=targets.to_dict('records'),
        inventory_sha256=digest(inventory),extra_inventory_sha256=digest(extra) if extra else None,
        authorization_sha256=digest(authorization),source_code_sha256=digest(Path(__file__)),baostock_version=importlib.metadata.version('baostock'),
        required_preserved_fields=['dividOperateDate','dividRegistDate','dividPayDate','dividStockMarketDate','dividCashPsBeforeTax','dividStocksPs','dividReserveToStockPs'],
        factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0)
    p=output/'plan.json'
    if p.exists() and json.loads(p.read_text())!=plan:raise ValueError('Resume plan changed')
    if not p.exists():write(p,plan)
    jobs=[(r.instrument_id,int(r.year),str(output)) for r in targets.itertuples(index=False)];receipts=[]
    print('Dated distribution source stock-years',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=connect) as pool:
        for i,r in enumerate(pool.map(one,jobs)):
            receipts.append(dict(instrument_id=r['instrument_id'],year=r['year'],status=r['status'],rows=len(r.get('rows',[]))))
            if i%100==0:print('Distribution records',i+1,'/',len(jobs),'rows',sum(v['rows'] for v in receipts),flush=True)
    pd.DataFrame(receipts).to_csv(output/'receipts.csv',index=False)
    write(output/'summary.json',dict(stock_years=len(jobs),decisions=pd.DataFrame(receipts).status.value_counts().to_dict(),
        distribution_records=sum(v['rows'] for v in receipts),empty_responses_are_not_zero_distribution_proof=True,
        shareholder_entitlements_certified=False,new_fits=0,new_backtests=0,factor_or_label_columns_decoded=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(plan_sha256=digest(p),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inventory','authorization','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--extra-inventory',type=Path);p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();run(args.inventory,args.authorization,args.output,args.workers,args.extra_inventory)
