"""Snapshot existing independent company-action calendars; read no strategy files."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from collect_full_history_evidence import write
from index_paths import WORKSPACE
from index_build.sources import digest
from index_build.bounded_json import authorized_quality_historical_rows


def run(inventory,authorization,output):
    if output.exists():raise ValueError('Use a fresh independent-calendar snapshot')
    f=pd.read_csv(inventory);codes=sorted(f.instrument_id.unique())
    start=f.trade_date.min();end=f.trade_date.max()
    if not '2025-01-01'<=start<=end<'2027-01-01':raise ValueError('Isolated reserved company-action scope only')
    authorized_quality_historical_rows('{"rows":[]}',['rows'],start,end,json.loads(authorization.read_text()))
    output.mkdir(parents=True)
    base=WORKSPACE/'A-Share/data/processed/a_share_final_holdout_v66/sources'
    for kind in ['cninfo','sina_calendar']:
        (output/'original'/kind).mkdir(parents=True);(output/'projected'/kind).mkdir(parents=True)
    def one(job):
        kind,code=job;path=base/'calendars'/kind/f'{code}.json'
        if not path.is_file():return dict(source_kind=kind,instrument_id=code,status='NOT_IN_LOCAL_CALENDAR_ARCHIVE')
        try:
            body=path.read_bytes();sha=hashlib.sha256(body).hexdigest();o=json.loads(body)
            if not o.get('ok') or o['code']!=code:raise ValueError('Calendar source identity or retrieval failure')
            if kind=='cninfo':allowed={'F006D','F044V','F011N','F010N','F012N','F018D','F020D','F023D','F025D','F007V','F001V'};date_key='F020D'
            else:allowed={'notice_date','ex_date','record_date','stock_listing_date','cash_per_ten','bonus_per_ten','reserve_per_ten'};date_key='ex_date'
            records=[{key:r.get(key) for key in allowed} for r in o['records'] if start<=str(r.get(date_key) or '')[:10]<=end]
            # Source archives contain only corporate actions. Retain their exact
            # bytes privately, and expose a separate allowlisted projection.
            original=output/'original'/kind/f'{code}.json';original.write_bytes(body)
            write(output/'projected'/kind/f'{code}.json',dict(source=o['source'],code=code,records=records,original_sha256=sha,
                source_semantics=o.get('source_semantics'),snapshot_is_not_historical_receipt=True))
            if digest(path)!=sha:raise ValueError('Source calendar changed while snapshotting')
            return dict(source_kind=kind,instrument_id=code,status='CAPTURED',source_path=str(path),original_sha256=sha,records=len(records))
        except Exception as e:return dict(source_kind=kind,instrument_id=code,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(one,[(kind,code) for kind in ['cninfo','sina_calendar'] for code in codes]))
    pd.DataFrame(receipts).to_csv(output/'receipts.csv',index=False)
    bulk=base/'actions/implemented_actions.parquet'
    columns=['instrument_id','EX_DIVIDEND_DATE','EQUITY_RECORD_DATE','PLAN_NOTICE_DATE','NOTICE_DATE','BONUS_RATIO','IT_RATIO','PRETAX_BONUS_RMB','ASSIGN_PROGRESS','IMPL_PLAN_PROFILE']
    b=pd.read_parquet(bulk,columns=columns);b=b.loc[b.instrument_id.isin(codes)&b.EX_DIVIDEND_DATE.str[:10].between(start,end)]
    b.to_parquet(output/'implemented_plan_profiles.parquet',index=False)
    write(output/'summary.json',dict(scope='independent_existing_company_action_calendars_only',codes=len(codes),bulk_records=len(b),
        source_statuses=pd.DataFrame(receipts).groupby(['source_kind','status']).size().rename('records').reset_index().to_dict('records'),
        source_bulk_sha256=digest(bulk),start=start,end=end,price_or_factor_or_label_columns_decoded=0,
        new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED',authorization_sha256=digest(authorization),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Independent corporate-action calendar snapshots completed',len(receipts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inventory','authorization','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.inventory,a.authorization,a.output)
