"""Extract a first-five-minute capacity proxy from the pinned raw parents.

This is NOT a measurement of auction volume. Official opening price is supplied
separately by unadjusted daily data, and is never used to size an auction order.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P=ROOT/"data/processed/a_share_end_to_end_v51/open_windows"
DATA=ROOT/"data/processed/a_share_audited_research_v49"
BASE=ROOT/"data/processed/a_share_research_20060104_20261125_v1/five_minute"
META={}
FIELDS=["security_id","instrument_id","trade_date","timestamp","open","high","low","close","shares","amount","quote_valid","trades_valid"]


def select(f):
    f=f.loc[f.timestamp.dt.hour.eq(9)&f.timestamp.dt.minute.eq(35)].copy()
    v=f.amount/f.shares.where(f.shares.gt(0))
    active=f.shares.gt(0)&f.amount.gt(0)
    f["trades_valid"] &= ~active | (np.isfinite(v)&v.ge(f.low-.010001)&v.le(f.high+.010001))
    return f


def one(task):
    part,chosen=task
    item=META["bar_partitions"][str(part)]
    path=P/"chunks"/f"{part}.parquet"
    receipt=path.with_suffix(".json")
    if receipt.exists():
        obj=json.loads(receipt.read_text())
        assert obj["parent_sha256"]==item["sha256"] and digest(path)==obj["sha256"]
        return obj
    source=BASE/item["path"]
    assert digest(source)==item["sha256"]
    f=pd.read_parquet(source,columns=FIELDS,filters=[("trade_date",">=",pd.Timestamp("2020-01-01")),("trade_date","<",pd.Timestamp("2025-01-01")),("instrument_id","in",chosen.instrument_id.unique().tolist())])
    f.trade_date=pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    f=select(f).merge(chosen[["instrument_id","trade_date"]],on=["instrument_id","trade_date"],how="inner",validate="one_to_one")
    f.to_parquet(path,index=False)
    obj=dict(path=str(path.relative_to(P)),rows=len(f),sha256=digest(path),parent_sha256=item["sha256"])
    write_json(receipt,obj)
    return obj


def run():
    (P/"chunks").mkdir(parents=True,exist_ok=True)
    if (P/"manifest.json").exists():
        return
    META.update(json.loads((BASE/"manifest.json").read_text()))
    idx=pd.read_parquet(BASE/"security_days.parquet",columns=["instrument_id","trade_date","bar_partition"],filters=[("trade_date",">=",pd.Timestamp("2020-01-01")),("trade_date","<",pd.Timestamp("2025-01-01"))])
    idx=idx.loc[~idx.instrument_id.str.startswith("bj.")].copy()
    idx.trade_date=pd.to_datetime(idx.trade_date).astype("datetime64[ns]")
    objects=[]
    with ThreadPoolExecutor(max_workers=20) as pool:
        for i,obj in enumerate(pool.map(one,list(idx.groupby("bar_partition",sort=True)))):
            objects.append(obj)
            if i%500==0:
                print("Opening raw partitions",i,flush=True)
    f=pd.concat([pd.read_parquet(P/o["path"]) for o in objects],ignore_index=True)
    b=select(pd.read_parquet(DATA/"bse_raw_bars.parquet",columns=FIELDS,filters=[("trade_date",">=",pd.Timestamp("2020-01-01")),("trade_date","<",pd.Timestamp("2025-01-01"))]))
    restored=select(pd.read_parquet(DATA/"restored_raw_bars.parquet",columns=FIELDS))
    f=pd.concat([f,b],ignore_index=True)
    rk=pd.MultiIndex.from_frame(restored[["security_id","trade_date"]])
    f=f.loc[~pd.MultiIndex.from_frame(f[["security_id","trade_date"]]).isin(rk)]
    f=pd.concat([f,restored],ignore_index=True)
    assert not f.duplicated(["security_id","trade_date"]).any() and f.trade_date.max()<pd.Timestamp("2025-01-01")
    f.to_parquet(P/"windows.parquet",index=False)
    write_json(P/"manifest.json",dict(rows=len(f),files=objects,sha256=digest(P/"windows.parquet"),parent_manifest_sha256=digest(BASE/"manifest.json"),bse_sha256=digest(DATA/"bse_raw_bars.parquet"),restored_sha256=digest(DATA/"restored_raw_bars.parquet"),holdout_accessed=False,auction_volume_observed=False,source_sha256=digest(__file__)))
    print("Opening capacity proxy extracted",len(f),flush=True)


if __name__=="__main__":
    run()
