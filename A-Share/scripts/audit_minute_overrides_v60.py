"""Audit all corrected/restored bars in addition to immutable raw parents."""
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from quant_research.full_market_minute_view import validate_bars

P=ROOT/"data/processed/a_share_full_rebuild_v60"
DATA=ROOT/"data/processed/a_share_audited_research_v60"


def main():
    records=[]
    for name in ("restored_raw_bars.parquet","bse_raw_bars.parquet"):
        f=pd.read_parquet(DATA/name).reset_index(drop=True)
        assert f.trade_date.max()<pd.Timestamp("2025-01-01")
        f["qfq_multiplier"]=1.
        g=validate_bars(f)
        v=f.amount/f.shares.where(f.shares.gt(0))
        # Compare usable VWAP semantics, not a nominal source trades_valid flag
        # that can also be present on zero-volume placeholder rows.
        old=(f.quote_valid&f.trades_valid&f.shares.gt(0)&f.amount.gt(0)
             &np.isfinite(v)&v.ge(f.low-.010001)&v.le(f.high+.010001))
        changes=old.ne(g.trades_valid)
        assert not changes.any(),"New effective input changes a formerly usable bar; rebuild affected labels first"
        conflicts=f.quote_valid&g.price_quality_invalid
        assert not conflicts.any() and not g.quantity_quality_invalid.any()
        records.append(dict(file=name,rows=len(f),quoted_price_time_key_conflicts=int(conflicts.sum()),
            negative_or_nonfinite_quantity_rows=int(g.quantity_quality_invalid.sum()),
            effective_trade_eligibility_changes=int(changes.sum()),source_nominal_invalid_trade_rows=int((~f.trades_valid).sum()),
            effective_invalid_trade_rows=int((~g.trades_valid).sum()),sha256=digest(DATA/name)))
        print("Minute override checked",name,len(f),flush=True)
    freeze_plan(P/"minute_override_quality_acceptance.json",dict(status="ALL_REPAIRED_BARS_CHECKED_WITH_UNCHANGED_USABLE_VWAP_SEMANTICS",
        records=records,rows=sum(r["rows"] for r in records),holdout_accessed=False,
        source_sha256=digest(__file__),quality_implementation_sha256=digest(ROOT/"src/quant_research/full_market_minute_view.py")))


if __name__=="__main__":main()
