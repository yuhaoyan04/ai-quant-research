"""Single-table research delivery: OHLC, filled native factors, Y and flags.

All source rows are retained, including ineligible securities and missing Y.
Only qualified signal-day peers supply imputation donors. The actual model
matrix is checked bit-for-bit after its declared float32 interface conversion.
"""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from quant_research.research_review import digest,freeze_plan
from research_end_to_end_v51 import P,DATA
from fit_rich_factor_study import write_json


def run():
    source=json.loads((P/"data_release.json").read_text())
    assert source["status"]=="FROZEN_FOR_RESEARCH" and not source["holdout_accessed"]
    target=P/"prepared_daily"
    target.mkdir(exist_ok=True)
    names=json.loads((P/"inputs/manifest.json").read_text())["factor_columns"]
    keys=pd.read_parquet(P/"inputs/keys.parquet",columns=["security_id","trade_date"])
    x=np.load(P/"inputs/raw.npy",mmap_mode="r")
    rows=[]
    files={}
    for year in range(2010,2025):
        output=target/f"year={year}/data.parquet"
        receipt=output.with_suffix(".json")
        if receipt.exists():
            obj=json.loads(receipt.read_text())
            assert digest(output)==obj["sha256"]
            rows.append(obj)
            files[str(output.relative_to(P))]=obj["sha256"]
            continue
        f=pd.read_parquet(DATA/f"daily/year={year}/data.parquet").sort_values(["trade_date","security_id"]).reset_index(drop=True)
        positions=np.flatnonzero(keys.trade_date.dt.year.to_numpy()==year)
        wanted=keys.iloc[positions]
        f["model_eligible"]=pd.MultiIndex.from_frame(f[["security_id","trade_date"]]).isin(pd.MultiIndex.from_frame(wanted))
        v=f[names].to_numpy(copy=True)
        missing=np.isnan(v)
        f["factor_missing_before_fill"]=missing.sum(axis=1)
        for _,ix in f.groupby("trade_date",sort=False).indices.items():
            donors=v[ix][f.model_eligible.to_numpy()[ix]]
            finite=np.isfinite(donors)
            available=finite.any(axis=0)
            med=np.zeros(len(names))
            if available.any():
                d=donors[:,available].copy()
                d[~finite[:,available]]=np.nan
                med[available]=np.nanmedian(d,axis=0)
            a=v[ix]
            rr,cc=np.nonzero(np.isnan(a))
            a[rr,cc]=med[cc]
            v[ix]=a
        assert not np.isnan(v).any()
        f[names]=v
        qualified=f.loc[f.model_eligible]
        assert np.array_equal(qualified.security_id.to_numpy(),wanted.security_id.to_numpy())
        assert np.array_equal(qualified[names].to_numpy().astype("float32"),x[positions])
        for col in ["open","high","low","close"]:
            f["adjusted_"+col]=f[col]*f.qfq_multiplier
        output.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(pa.Table.from_pandas(f,preserve_index=False),output,compression="zstd")
        obj=dict(year=year,rows=len(f),eligible_rows=int(f.model_eligible.sum()),filled_cells=int(missing.sum()),source_sha256=digest(DATA/f"daily/year={year}/data.parquet"),sha256=digest(output),model_interface_exact=True)
        write_json(receipt,obj)
        rows.append(obj)
        files[str(output.relative_to(P))]=obj["sha256"]
        print("Integrated daily table",year,len(f),flush=True)
    manifest=dict(rows=sum(r["rows"] for r in rows),eligible_rows=sum(r["eligible_rows"] for r in rows),factor_columns=names,labels=["open1d","open5d","close1d","close5d","vwap1d","vwap5d"],holdout_accessed=False,price_columns="raw OHLC plus adjusted_* display prices; only the explicit 61 factor columns are X",imputation="Signal-day finite median from model-eligible peers, all-missing zero. Never fill Y/OHLC; source infinities retained",all_source_rows_retained=True,model_interface_exact=True,files=files,parent_release_sha256=digest(P/"data_release.json"),source_sha256=digest(__file__))
    freeze_plan(P/"training_table_release.json",dict(status="FROZEN_FOR_RESEARCH",**manifest))
    pd.DataFrame(rows).to_csv(P/"data_audit/integrated_daily_quality.csv",index=False)
    print("Integrated dataset frozen",manifest["rows"],manifest["eligible_rows"],flush=True)


if __name__=="__main__":
    run()
