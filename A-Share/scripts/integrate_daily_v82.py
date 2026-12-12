"""One research daily table with all candidate factors, raw/causal OHLC and sealed labels."""
import json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B,P,save

NAMES=None
def one(year):
    target=B/f"daily/year={year}/data.parquet";receipt=target.with_suffix(".json")
    if receipt.exists():
        r=json.loads(receipt.read_text());require(sha256(target)==r["sha256"],"Integrated daily changed");return r
    path=P/f"daily/year={year}/data.parquet";source=pd.read_parquet(path)
    added=pd.read_parquet(B/f"raw_factors/year={year}/data.parquet")
    extras=[n for n in NAMES if n not in source]
    result=source.merge(added[["security_id","trade_date",*extras]],on=["security_id","trade_date"],how="left",validate="one_to_one")
    require(len(result)==len(source) and result.security_id.equals(source.security_id) and result.trade_date.equals(source.trade_date),"Daily join changed row identity")
    for n in ["open","high","low","close"]:
        result["causal_"+n]=result[n]*np.exp(result.qfq_log_scale)
    for label in ["open1d","open5d","close1d","close5d","vwap1d","vwap5d","close_to_open","open_to_close"]:
        require(np.array_equal(result[label].to_numpy(),source[label].to_numpy(),equal_nan=True),"Daily integration changed label "+label)
    target.parent.mkdir(parents=True,exist_ok=True);result.to_parquet(target,index=False,compression="zstd")
    r=dict(year=year,rows=len(result),sha256=sha256(target),parent_sha256=sha256(path),factor_raw_sha256=sha256(B/f"raw_factors/year={year}/data.parquet"),
           source_sha256=sha256(__file__),labels_equal=True,causal_ohlc="raw_OHLC * exp(qfq_log_scale), no later anchor")
    save(receipt,r);print("Integrated daily",year,len(result),flush=True);return r

def main():
    global NAMES
    require(json.loads((B/"factor_acceptance.json").read_text())["status"]=="PASS","Factors not accepted")
    NAMES=json.loads((B/"inputs/manifest.json").read_text())["factor_columns"]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context("fork")) as pool:rows=list(pool.map(one,range(2010,2025)))
    save(B/"daily_acceptance.json",dict(status="PASS",rows=sum(r["rows"] for r in rows),factors=len(NAMES),partitions=rows,holdout_accessed=False))
if __name__=="__main__":main()
