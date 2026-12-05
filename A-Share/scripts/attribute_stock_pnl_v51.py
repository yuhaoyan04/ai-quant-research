"""Derived stock-day PnL ledger, including positions completely sold that day.

The original account files are never modified. Quantity changes come solely
from saved real fills and accepted action-unit conversions. Summed stock PnL
must reproduce each daily account PnL after fees and borrowing.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import gc
import multiprocessing
import numpy as np
import pandas as pd
from research_end_to_end_v51 import P,DATA
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

OPEN={}
CLOSE={}


def one(case):
    source=P/"accounts"/case
    out=P/"stock_attribution"/case
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/"receipt.json"
    if receipt.exists():
        r=json.loads(receipt.read_text())
        assert r["account_receipt_sha256"]==digest(source/"receipt.json") and r["sha256"]==digest(out/"stock_pnl.parquet")
        return r
    n=pd.read_parquet(source/"nav.parquet")
    p=pd.read_parquet(source/"positions.parquet")
    f=pd.read_parquet(source/"fills.parquet")
    a=pd.read_parquet(source/"actions.parquet")
    held={d:{r.security_id:r for r in z.itertuples(index=False)} for d,z in p.groupby("trade_date")}
    fills={d:list(z.itertuples(index=False)) for d,z in f.groupby("trade_date")}
    actions={} if a.empty else {d:{r.security_id:r for r in z.itertuples(index=False)} for d,z in a.groupby("trade_date")}
    previous={}
    records=[]
    for dayrow in n.itertuples(index=False):
        day=dayrow.trade_date
        today=held.get(day,{})
        activity=fills.get(day,[])
        fills_by_stock={}
        for fill in activity:
            fills_by_stock.setdefault(fill.security_id,[]).append(fill)
        changes=actions.get(day,{})
        names=sorted(set(previous)|set(today)|{r.security_id for r in activity})
        borrow_basis={s:max(0,-r.shares*r.mark) for s,r in previous.items()}
        total_borrow=sum(borrow_basis.values())
        dayrecords=[]
        for sid in names:
            old=previous.get(sid)
            change=changes.get(sid)
            q0=change.new_shares if change is not None else old.shares if old is not None else 0
            p0=change.reference_price if change is not None else old.mark if old is not None else 0
            current=today.get(sid)
            o=OPEN.get((day,sid),p0)
            c=current.mark if current is not None else CLOSE.get((day,sid),p0)
            sf=fills_by_stock.get(sid,[])
            overnight=q0*(o-p0)
            intraday=q0*(c-o)+sum((1 if r.side=="buy" else -1)*r.shares*(c-r.fill_price) for r in sf)
            fees=sum(r.fee for r in sf)
            borrow=dayrow.borrow_fee*borrow_basis.get(sid,0)/total_borrow if total_borrow else 0
            dayrecords.append(dict(trade_date=day,security_id=sid,shares_after_action=q0,shares_close=current.shares if current is not None else 0,reference_close=p0,official_open=o,valuation_close=c,overnight_return=o/p0-1 if p0>0 else np.nan,open_to_close_return=c/o-1 if o>0 else np.nan,overnight_pnl=overnight,intraday_pnl=intraday,fees=fees,borrow=borrow,net_pnl=overnight+intraday-fees-borrow,**{f"sleeve_{i}_shares_close":getattr(current,f"sleeve_{i}_shares") if current is not None else 0 for i in range(5)}))
        np.testing.assert_allclose(sum(r["overnight_pnl"] for r in dayrecords),dayrow.overnight_pnl,atol=.02,rtol=0)
        np.testing.assert_allclose(sum(r["intraday_pnl"] for r in dayrecords),dayrow.intraday_pnl,atol=.02,rtol=0)
        records.extend(dayrecords)
        previous=today
    frame=pd.DataFrame(records)
    pnl=frame.groupby("trade_date").net_pnl.sum().reindex(n.trade_date,fill_value=0)
    np.testing.assert_allclose(pnl,n.nav-n.nav.shift().fillna(1e8),atol=.1,rtol=0)
    frame.to_parquet(out/"stock_pnl.parquet",index=False)
    r=dict(rows=len(frame),case=case,account_receipt_sha256=digest(source/"receipt.json"),sha256=digest(out/"stock_pnl.parquet"),daily_pnl_passed=True,source_sha256=digest(__file__),holdout_accessed=False)
    write_json(receipt,r)
    return r


def run():
    gc.disable()
    f=pd.read_parquet(DATA/"market.parquet",columns=["security_id","trade_date","open","close"])
    f.trade_date=pd.to_datetime(f.trade_date).dt.date
    OPEN.update({(d,s):float(o) for s,d,o,c in f.itertuples(index=False,name=None) if np.isfinite(o) and o>0})
    CLOSE.update({(d,s):float(c) for s,d,o,c in f.itertuples(index=False,name=None) if np.isfinite(c) and c>=0})
    cases=pd.read_csv(P/"final_results.csv").id.tolist()
    with ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context("fork")) as pool:
        result=list(pool.map(one,cases))
    write_json(P/"stock_attribution_acceptance.json",dict(accounts=len(result),all_daily_pnl_passed=True,holdout_accessed=False,receipts={r["case"]:digest(P/"stock_attribution"/r["case"]/"receipt.json") for r in result}))


if __name__=="__main__":
    run()
