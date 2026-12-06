"""Scan every pinned minute partition without viewing held-out observations.

Raw-source anomalies are counted separately from usable observations. Historical
quantity/turnover disagreements are diagnostic; only invalid price geometry or
time/key ambiguity can block use of an otherwise quoted bar.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import threading
import time
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

BASE=ROOT/"data/processed/a_share_research_20060104_20261125_v1/five_minute"
OUT=ROOT/"data/processed/a_share_full_rebuild_v60/minute_audit"


def one(task):
    key,item=task;path=BASE/item["path"];receipt=OUT/"parts"/f"{key}.json"
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old.get("ok") and old["parent_sha256"]==item["sha256"]:return old
    last=None
    for attempt in range(3):
        try:
            assert digest(path)==item["sha256"]
            f=pd.read_parquet(path,columns=["security_id","instrument_id","trade_date","timestamp","open","high","low","close","shares","amount","quote_valid","trades_valid"],
                filters=[("trade_date",">=",pd.Timestamp("2006-01-01")),("trade_date","<",pd.Timestamp("2025-01-01"))])
            prices=f[["open","high","low","close"]]
            geometry=(np.isfinite(prices).all(axis=1)&prices.gt(0).all(axis=1)&f.high.ge(prices.max(axis=1))&f.low.le(prices.min(axis=1)))
            duplicates=f.duplicated(["security_id","timestamp"])
            offgrid=f.timestamp.dt.minute.mod(5).ne(0)|f.timestamp.dt.second.ne(0)
            wrongday=f.timestamp.dt.normalize().ne(f.trade_date)
            result=dict(part=key,ok=True,parent_sha256=item["sha256"],research_rows=len(f),
                duplicate_keys=int(duplicates.sum()),off_grid_timestamps=int(offgrid.sum()),wrong_date=int(wrongday.sum()),
                quoted_geometry_conflicts=int((f.quote_valid&~geometry).sum()),
                all_raw_geometry_conflicts=int((~geometry).sum()),
                negative_quantities=int((f.shares.lt(0)|f.amount.lt(0)).sum()),
                quote_without_positive_trades=int((f.quote_valid&~(f.shares.gt(0)&f.amount.gt(0))).sum()),
                holdout_accessed=False)
            bad=f.loc[f.quote_valid&(~geometry|duplicates|offgrid|wrongday)]
            result["price_time_examples"]=bad.head(3).assign(trade_date=lambda x:x.trade_date.astype(str),timestamp=lambda x:x.timestamp.astype(str)).to_dict("records")
            write_json(receipt,result);return result
        except Exception as error:last=repr(error);time.sleep(attempt+1)
    result=dict(part=key,ok=False,parent_sha256=item["sha256"],error=last,holdout_accessed=False)
    write_json(receipt,result);return result


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"parts").mkdir(exist_ok=True)
    manifest=BASE/"manifest.json";m=json.loads(manifest.read_text())
    rows=[];tasks=list(m["bar_partitions"].items())
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures=[pool.submit(one,t) for t in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows)%1000==0:print("Raw minute partition audit",len(rows),"/",len(tasks),flush=True)
    numeric=["research_rows","duplicate_keys","off_grid_timestamps","wrong_date","quoted_geometry_conflicts","all_raw_geometry_conflicts","negative_quantities","quote_without_positive_trades"]
    frame=pd.DataFrame([{k:v for k,v in r.items() if k!="price_time_examples"} for r in rows]);frame.to_csv(OUT/"all_partitions.csv",index=False)
    result=dict(status="RAW_SOURCE_INVENTORY_NOT_EFFECTIVE_OVERRIDE_ACCEPTANCE",partitions=len(tasks),finished=len(rows),
        failed=sum(not r["ok"] for r in rows),totals={name:sum(r.get(name,0) for r in rows) for name in numeric},
        examples=[r for r in rows if r.get("price_time_examples") or not r["ok"]],
        parent_manifest_sha256=digest(manifest),holdout_accessed=False,source_sha256=digest(__file__))
    write_json(OUT/"summary.json",result)
    print("Minute raw inventory complete",{k:v for k,v in result.items() if k!="examples"},flush=True)


if __name__=="__main__":main()
