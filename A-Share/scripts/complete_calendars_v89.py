"""Append verified payment/listing calendars; never overwrite frozen registries.

Collect the entire 775-row queue, independent of a strategy's chosen holdings.
CNINFO pay/credit dates and Sina explicit share-listing dates remain distinct.
"""
import json
from concurrent.futures import ThreadPoolExecutor,as_completed
from decimal import Decimal
from datetime import date
from pathlib import Path
from collections import defaultdict
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.historical_identifiers import intervals_from_history,resolve_at
from build_entitlement_registry_v56 import reconcile,num
from build_factors_v82 import save
import collect_holdout_calendars_v66 as collector

B=ROOT/'data/processed/a_share_development_v89';S=ROOT/'data/processed/a_share_final_evaluation_v88';OLD=ROOT/'data/processed/a_share_final_holdout_v66'


def build():
    queue=pd.read_csv(S/'physical/inputs/calendar_review_queue.csv');wanted=set(zip(queue.code,queue.ex_date));nominal=defaultdict(list);candidates=defaultdict(list)
    for row in pd.read_parquet(OLD/'sources/actions/implemented_actions.parquet').to_dict('records'):
        nominal[row['instrument_id'],row['EX_DIVIDEND_DATE'][:10]].append(row)
    files={}
    for kind in ['cninfo','sina_calendar']:
        for path in (B/'sources/calendars'/kind).glob('*.json'):
            obj=json.loads(path.read_text())
            if not obj.get('ok'):continue
            files[str(path.relative_to(ROOT))]=sha256(path)
            for r in obj['records']:
                if kind=='cninfo':
                    row=dict(code=obj['code'],dividOperateDate=r['F020D'],dividRegistDate=r.get('F018D'),dividPayDate=r.get('F023D'),
                        stock_credit_date=r.get('F025D'),dividCashPsBeforeTax=str(num(r.get('F012N'))/10),
                        dividStocksPs=str(num(r.get('F010N'))/10),dividReserveToStockPs=str(num(r.get('F011N'))/10),
                        leg_type=r.get('F044V'),leg_id=str((r.get('F044V'),r.get('F001V'),r.get('F006D'))))
                    if r.get('F006D'):require(str(r['F006D'])[:10]<str(r['F020D'])[:10],'Announcement after action')
                else:
                    row=dict(code=obj['code'],dividOperateDate=r['ex_date'],dividRegistDate=r.get('record_date'),
                        dividStockMarketDate=r.get('stock_listing_date'),dividCashPsBeforeTax=str(num(r.get('cash_per_ten'))/10),
                        dividStocksPs=str(num(r.get('bonus_per_ten'))/10),dividReserveToStockPs=str(num(r.get('reserve_per_ten'))/10))
                row.update(source_kind=kind,source_path=str(path.relative_to(ROOT)));candidates[obj['code'],row['dividOperateDate'][:10]].append(row)
    ids=pd.read_parquet(S/'history.parquet',columns=['instrument_id','security_id','trade_date']);intervals=intervals_from_history(ids);del ids
    good=[];remaining=[]
    for item in queue.to_dict('records'):
        code,ex=item['code'],item['ex_date'];rows=candidates[code,ex]
        try:
            if not rows:raise ValueError('No complete public calendar returned')
            records=sorted({str(r.get('dividRegistDate') or '')[:10] for r in rows});records=[r for r in records if len(r)==10]
            sid=resolve_at(intervals,code,records[0] if records else ex)
            event=reconcile(rows,nominal[code,ex],sid);r=dict(event.__dict__)
            for k,v in r.items():
                if isinstance(v,Decimal):r[k]=str(v)
                elif hasattr(v,'isoformat'):r[k]=v.isoformat()
            good.append(r)
        except Exception as e:remaining.append(dict(item,new_reason=str(e)))
    dest=B/'calendar_inputs';dest.mkdir(exist_ok=True)
    old=pd.read_parquet(S/'physical/inputs/distributions_working.parquet');extra=pd.DataFrame(good,columns=old.columns)
    require(not set(old.event_id)&set(extra.event_id),'New calendar would replace an existing event')
    combined=pd.concat([old,extra],ignore_index=True);require(combined.event_id.is_unique,'Duplicate action identity')
    combined.to_parquet(dest/'distributions_working.parquet',index=False);pd.DataFrame(remaining,columns=list(queue.columns)+['new_reason']).to_csv(dest/'calendar_review_queue.csv',index=False)
    extra.to_parquet(dest/'added_distributions.parquet',index=False)
    save(dest/'manifest.json',dict(status='APPENDED_WITH_UNRESOLVED_QUEUE',original=len(old),added=len(extra),remaining=len(remaining),
        original_registry_sha256=sha256(S/'physical/inputs/distributions_working.parquet'),source_files=files,
        source_sha256=sha256(__file__),original_events_replaced=0,no_missing_dates_inferred=True,
        new_registry_sha256=sha256(dest/'distributions_working.parquet'),pending_sha256=sha256(dest/'calendar_review_queue.csv')))
    print('CALENDAR APPEND',len(old),'+',len(extra),'remaining',len(remaining),flush=True)


def main():
    collector.P=B/'sources/calendars';collector.P.mkdir(parents=True,exist_ok=True)
    queue=pd.read_csv(S/'physical/inputs/calendar_review_queue.csv');codes=sorted(set(queue.code));tasks=[(kind,code) for kind in ['cninfo','sina_calendar'] for code in codes]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(collector.fetch,t) for t in tasks];completed=0;ok=0
        for f in as_completed(futures):
            completed+=1;ok+=bool(f.result())
            if completed%25==0 or completed==len(tasks):print('PUBLIC CALENDARS',completed,'/',len(tasks),'OK',ok,flush=True)
    build()


if __name__=='__main__':main()
