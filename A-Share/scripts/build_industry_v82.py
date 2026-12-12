"""Dated historical sector joins. Never backfill a later snapshot to an earlier day."""
import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.risk_exposure import normalize_csrc_industry
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B,P,save

def main():
    source=ROOT/"data/a_share_full/industry_snapshot_baostock.parquet"
    manifest=ROOT/"data/a_share_full/daily_manifest.json"
    expected=json.loads(manifest.read_text())["references"][source.name]["sha256"]
    require(sha256(source)==expected,"Industry source differs from download manifest")
    x=pq.read_table(source,filters=[("asof_date","<","2025-01-01")]).to_pandas()
    x["snapshot_date"]=pd.to_datetime(x.asof_date).astype("datetime64[ns]");x["update_date"]=pd.to_datetime(x.update_date,errors="coerce").astype("datetime64[ns]")
    require(not x.duplicated(["instrument_id","snapshot_date"]).any(),"Duplicate industry snapshot")
    rejected=x.update_date.isna()|(x.update_date>x.snapshot_date)
    x=x.loc[~rejected].copy()
    x["industry"]=x.industry_raw.map(lambda s:normalize_csrc_industry(s)[2]).fillna("UNKNOWN")
    keys=pd.read_parquet(P/"inputs/keys.parquet",columns=["security_id","instrument_id","trade_date"])
    keys["_order"]=np.arange(len(keys))
    out=pd.merge_asof(keys.sort_values("trade_date"),x[["instrument_id","snapshot_date","update_date","industry"]].sort_values("snapshot_date"),
        left_on="trade_date",right_on="snapshot_date",by="instrument_id",direction="backward",allow_exact_matches=True).sort_values("_order")
    out["industry"]=out.industry.fillna("UNKNOWN")
    valid=out.snapshot_date.notna()
    require((out.loc[valid,"snapshot_date"]<=out.loc[valid,"trade_date"]).all() and
            (out.loc[valid,"update_date"]<=out.loc[valid,"trade_date"]).all(),"Future industry exposure")
    path=B/"industry_keys.parquet";out.drop(columns="_order").to_parquet(path,index=False)
    save(B/"industry_acceptance.json",dict(status="PASS",rows=len(out),coverage=float(out.industry.ne("UNKNOWN").mean()),
         research_snapshots=int(x.snapshot_date.nunique()),rejected_records=int(rejected.sum()),last_snapshot=str(x.snapshot_date.max()),
         dates_checked=True,source_sha256=expected,download_manifest_sha256=sha256(manifest),output_sha256=sha256(path),
         limitation="Vendor historical as-of classification, independently checked clocks; original revision vintages not supplied.",
         holdout_accessed=False))
    print(json.loads((B/"industry_acceptance.json").read_text()))
if __name__=="__main__":main()
