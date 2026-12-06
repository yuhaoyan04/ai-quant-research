"""Single throttled session for explicit shareholder payment/listing calendars."""
import argparse,json,time
from datetime import datetime,timezone
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.providers.baostock import BaoStockProvider
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tasks');a=ap.parse_args()
    queue=pd.read_csv(a.tasks or P/'entitlements_working/calendar_review_queue.csv')
    if not a.tasks:queue=queue.loc[queue.reason.str.contains('stock|conflict|multi_leg|payment date')]
    tasks=sorted({(r.code,str(r.ex_date)[:4]) for r in queue.itertuples()})
    out=P/'sources/calendars/baostock';out.mkdir(parents=True,exist_ok=True)
    failed=[]
    with BaoStockProvider(socket_timeout_seconds=20,max_attempts=4) as provider:
        for i,(code,year) in enumerate(tasks,1):
            dest=out/f'{code}__{year}.json'
            if dest.exists():
                obj=json.loads(dest.read_text())
                if obj.get('error_code')=='0':continue
            try:
                frame=provider._retry('dividend calendar',lambda:provider._frame(
                    provider._bs.query_dividend_data(code=code,year=year,yearType='operate'),'dividend calendar'))
            except Exception as err:
                failed.append(dict(code=code,year=year,error=str(err)));continue
            frame=frame.loc[frame.dividOperateDate.between('2025-01-01','2026-11-25')]
            write_json(dest,dict(code=code,year=year,error_code='0',error_msg='',fields=list(frame.columns),rows=frame.to_numpy().tolist(),
                downloaded_at=datetime.now(timezone.utc).isoformat(),holdout_accessed=True,source='BaoStock query_dividend_data operate'))
            time.sleep(.5)
            if i%25==0 or i==len(tasks):print('Actual BaoStock calendars',i,'/',len(tasks),flush=True)
    write_json(out/'collection_status.json',dict(requested=len(tasks),failed=failed,source_sha256=digest(__file__)))
    print('Dated public calendars',len(tasks),'retryable',len(failed),flush=True)


if __name__=='__main__':main()
