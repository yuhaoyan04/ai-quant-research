"""Measure actual holdings across unresolved reference links; never smooth them."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from research_end_to_end_v51 import P,DATA
from fit_rich_factor_study import write_json

BAD=None
NEXT=None


def one(path):
    meta=json.loads(path.read_text())
    f=pd.read_parquet(path.parent/"positions.parquet",columns=["trade_date","security_id","shares","mark"])
    f.trade_date=f.trade_date.map(NEXT)
    match=f.merge(BAD,on=["security_id","trade_date"],how="inner",validate="many_to_one")
    nav=pd.read_parquet(path.parent/"nav.parquet",columns=["trade_date","nav"])
    previous_nav=nav.assign(previous_nav=nav.nav.shift().fillna(1e8))[["trade_date","previous_nav"]]
    match=match.merge(previous_nav,on="trade_date",validate="many_to_one")
    match["exposed_value"]=(match.shares*match.mark).abs()
    match["exposed_weight"]=match.exposed_value/match.previous_nav
    summary=dict(id=path.parent.name,unresolved_security_days=len(match),self_consistent_unknown_action_days=int(match.consistent.sum()),max_exposed_weight=float(match.exposed_weight.max()) if len(match) else 0)
    if len(match):
        match["id"]=path.parent.name
    return summary,match


def run():
    global BAD,NEXT
    f=pd.read_parquet(DATA/"market.parquet",columns=["security_id","trade_date","qfq_status","return_reference_consistent"])
    f.trade_date=pd.to_datetime(f.trade_date).dt.date
    days=sorted(f.trade_date.unique())
    NEXT=dict(zip(days[:-1],days[1:]))
    BAD=f.loc[f.qfq_status.eq("unconfirmed_action_break"),["security_id","trade_date","return_reference_consistent"]].copy()
    BAD["consistent"]=BAD.return_reference_consistent.fillna(False).astype(bool)
    BAD=BAD.drop(columns="return_reference_consistent")
    paths=sorted((P/"accounts").glob("*/receipt.json"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(one,paths))
    pd.DataFrame([r[0] for r in results]).to_csv(P/"unconfirmed_exposure.csv",index=False)
    details=pd.concat([r[1] for r in results if len(r[1])],ignore_index=True) if any(len(r[1]) for r in results) else pd.DataFrame()
    details.to_parquet(P/"unconfirmed_exposure_details.parquet",index=False)
    write_json(P/"unconfirmed_exposure.json",dict(accounts_checked=len(paths),matched_security_days=len(details),self_consistent_unconfirmed_held=int(details.consistent.sum()) if len(details) else 0,holdout_accessed=False,interpretation="Exposure diagnosis only. No unexplained reference is converted into an action or credited as profit."))
    print("Unconfirmed action exposure",len(paths),len(details),int(details.consistent.sum()) if len(details) else 0,flush=True)


if __name__=="__main__":
    run()
