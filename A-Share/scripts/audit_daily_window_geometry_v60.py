"""Reproducible offline geometry checks, never an intraday eligibility filter."""
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan

P=ROOT/"data/processed/a_share_full_rebuild_v60"
DATA=ROOT/"data/processed/a_share_audited_research_v60"


def main():
    f=pd.read_parquet(DATA/"history.parquet",columns=["security_id","trade_date","observed_trade","open","high","low","close","volume","amount"])
    quoted=f.loc[f.observed_trade]
    prices=quoted[["open","high","low","close"]]
    bad=(~np.isfinite(prices).all(axis=1)|~prices.gt(0).all(axis=1)
         |quoted.high.lt(prices.max(axis=1))|quoted.low.gt(prices.min(axis=1))
         |quoted.volume.lt(0)|quoted.amount.lt(0))
    assert not bad.any(),"Observed daily price/quantity geometry requires source repair"
    w=pd.read_parquet(DATA/"raw_windows.parquet")
    w=w.merge(f[["security_id","trade_date","observed_trade","high","low"]],on=["security_id","trade_date"],suffixes=("","_daily"),validate="one_to_one")
    w["raw_vwap"]=w.amount/w.shares.where(w.shares.gt(0))
    valid=w.observed_trade.fillna(False)&w.quote_valid&w.trades_valid&w.shares.gt(0)&w.amount.gt(0)
    tolerance=.010001+2e-6*np.maximum(w.high_daily.abs(),w.low_daily.abs())
    conflict=valid&((w.raw_vwap.lt(w.low_daily-tolerance)|w.raw_vwap.gt(w.high_daily+tolerance))
                    |(w.close.lt(w.low_daily-tolerance)|w.close.gt(w.high_daily+tolerance)))
    assert not conflict.any(),"Tail endpoint/source unit mismatch requires repair"
    for name in ("daily_geometry_conflicts.parquet","tail_daily_range_candidates.parquet"):
        assert len(pd.read_parquet(P/name))==0
    freeze_plan(P/"daily_window_geometry_acceptance.json",dict(status="OBSERVED_DAILY_AND_ACTIVE_TAIL_GEOMETRY_PASSED",
        historical_rows=len(f),observed_daily_rows=len(quoted),window_rows=len(w),active_tail_rows=int(valid.sum()),
        daily_conflicts=int(bad.sum()),tail_conflicts=int(conflict.sum()),
        daily_future_extrema_used_for_intraday_eligibility=False,holdout_accessed=False,
        files={str((DATA/name).relative_to(ROOT)):digest(DATA/name) for name in ("history.parquet","raw_windows.parquet")},
        evidence={name:digest(P/name) for name in ("daily_geometry_conflicts.parquet","tail_daily_range_candidates.parquet")},
        source_sha256=digest(__file__)))
    print("Daily/tail offline geometry accepted",len(quoted),int(valid.sum()),flush=True)


if __name__=="__main__":main()
