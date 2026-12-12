"""Bounded public official benchmark requests. No post-2024 series enters evaluation."""
import json,time
from pathlib import Path
import requests,numpy as np,pandas as pd
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B,save
from quant_research.performance_attribution_v82 import align_total_return

URL="https://www.csindex.com.cn/csindex-home/perf/index-perf"
def main():
    dest=B/"benchmark_total_return";dest.mkdir(exist_ok=True)
    source=dest/"H00300_20091201_20241231.json"
    request=dict(indexCode="H00300",startDate="20091201",endDate="20241231")
    if not source.exists():
        response=requests.get(URL,params=request,headers={"Referer":"https://www.csindex.com.cn/","User-Agent":"Mozilla/5.0"},timeout=45)
        response.raise_for_status();payload=response.json()
        require(str(payload.get("code"))=="200" and isinstance(payload.get("data"),list),"Official API schema")
        # Check requested boundary before using any numerical observations.
        dates=[str(r["tradeDate"]) for r in payload["data"]]
        require(dates and min(dates)>="20091201" and max(dates)<="20241231","Provider ignored bounded research request")
        source.write_bytes(response.content)
    payload=json.loads(source.read_text());frame=pd.DataFrame(payload["data"])
    require(frame.indexCode.eq("H00300").all() and frame.indexNameCnAll.str.contains("全收益").all(),"Wrong index identity")
    frame["trade_date"]=pd.to_datetime(frame.tradeDate,format="%Y%m%d")
    frame=frame.sort_values("trade_date")
    require(frame.trade_date.is_unique and frame.trade_date.max()<pd.Timestamp("2025-01-01"),"Benchmark dates")
    frame["close"]=pd.to_numeric(frame.close)
    require(np.isfinite(frame.close).all() and frame.close.gt(0).all(),"Invalid index level")
    full_calendar=pd.read_parquet(B.parent.parent/"a_share_full/calendar.parquet")
    full_calendar["date"]=pd.to_datetime(full_calendar.cal_date).astype("datetime64[ns]")
    trading=pd.DatetimeIndex(full_calendar.loc[full_calendar.is_open.eq("1") & full_calendar.date.lt("2025-01-01"),"date"])
    calendar=pd.read_parquet(B.parent/"a_share_benchmark_repair_v80/benchmark_indices.parquet",columns=["trade_date","instrument_id"])
    calendar=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.instrument_id.eq("sh.000300"),"trade_date"]))
    extra=frame.loc[frame.trade_date.ge("2010-01-01") & ~frame.trade_date.isin(calendar)]
    closed=set(full_calendar.loc[full_calendar.is_open.eq("0"),"date"])
    require(all(d in closed for d in extra.trade_date),"Unexplained benchmark date outside the exchange calendar")
    extra.to_parquet(dest/"official_nontrading_rows.parquet",index=False)
    research=align_total_return(frame.set_index("trade_date").close,trading)
    require(pd.DatetimeIndex(research.trade_date).as_unit("ns").equals(calendar.sort_values().as_unit("ns")) and research.total_return.notna().all(),"Incomplete total-return calendar")
    anchor=frame.loc[frame.trade_date.eq(trading[trading<pd.Timestamp("2010-01-01")][-1]),"close"].iloc[0]
    require(abs(np.prod(1+research.total_return)-research.close.iloc[-1]/anchor)<1e-10,"Benchmark compounding lost an interval")
    research.to_parquet(dest/"csi300_total_return.parquet",index=False)
    save(dest/"acceptance.json",dict(status="PASS",url=URL,request=request,rows=len(research),first=str(research.trade_date.min()),
         last=str(research.trade_date.max()),source_sha256=sha256(source),output_sha256=sha256(dest/"csi300_total_return.parquet"),
         role="Descriptive benchmark only; no model features, prediction, training mask or promotion gate changes.",
         official_nontrading_dates=extra.trade_date.dt.strftime("%Y-%m-%d").tolist(),
         calendar_alignment="Align official levels to actual trading closes first, then calculate returns. Intervening holiday changes remain in the next close-to-close return.",
         holiday_proof="https://www.sse.com.cn/disclosure/announcement/general/c/c_20180606_4567900.shtml",
         source_note="Official current factsheet was consulted only to identify H00300; it contained later public index summaries. Those summaries are not used for models, comparison selection or strategy evaluation.",
         model_strategy_holdout_accessed=False,post2024_numerical_series_used=False))
    print("Official total-return benchmark accepted",len(research),flush=True)
if __name__=="__main__":main()
