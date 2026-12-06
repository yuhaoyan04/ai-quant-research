"""Connect the full raw scan with the effective quality-aware minute interface."""
import json
import numpy as np
import pandas as pd
from quant_research.full_market_minute_view import validate_bars
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

P=ROOT/"data/processed/a_share_full_rebuild_v60"
DATA=ROOT/"data/processed/a_share_audited_research_v60"


def main():
    directory=P/"minute_audit";s=json.loads((directory/"summary.json").read_text())
    assert s["failed"]==0 and all(s["totals"][n]==0 for n in ("duplicate_keys","off_grid_timestamps","wrong_date"))
    bad=pd.read_parquet(directory/"price_quantity_conflicts.parquet")
    # This validation uses only the bar's own fields; never the later day range.
    bad["qfq_multiplier"]=1.
    effective=validate_bars(bad)
    assert not effective.trades_valid.any()
    assert effective.loc[effective.price_quality_invalid,"qfq_close"].isna().all()
    effective.to_parquet(directory/"quarantined_bar_examples.parquet",index=False)
    clock=bad.timestamp.dt.strftime("%H:%M")
    critical=bad.trade_date.ge("2010-01-01")&clock.isin(["09:35","14:45","14:55"])
    assert not critical.any(),"Rebuild windows/model labels before promoting changed critical quotes"
    assert len(pd.read_parquet(P/"tail_daily_range_candidates.parquet"))==0
    assert len(pd.read_parquet(P/"daily_geometry_conflicts.parquet"))==0
    result=dict(status="FULL_RAW_SCAN_PLUS_EFFECTIVE_QUALITY_CONTRACT_ACCEPTED",research_rows_scanned=s["totals"]["research_rows"],
        parent_partitions_verified=s["partitions"],known_conflicting_raw_rows=len(bad),
        price_geometry_rows=int(effective.price_quality_invalid.sum()),negative_quantity_rows=int(effective.quantity_quality_invalid.sum()),
        all_known_conflicts_unusable_for_trade_price=True,changed_research_decision_entry_exit_bars=int(critical.sum()),
        all_active_tail_endpoints_within_daily_range=True,all_observed_daily_OHLC_geometry_valid=True,
        raw_source_values_preserved=True,unproved_replacement_prices_not_invented=True,
        daily_future_extrema_used_for_intraday_decisions=False,
        effective_minute_view="quant_research.full_market_minute_view.FullMarketMinuteView",
        data_release_sha256=digest(DATA/"release.json"),
        source_scan_sha256=digest(directory/"summary.json"),
        quality_implementation_sha256=digest(ROOT/"src/quant_research/full_market_minute_view.py"),
        source_sha256=digest(__file__),holdout_accessed=False)
    freeze_plan(P/"minute_quality_release.json",result)
    print("Minute quality release accepted",result,flush=True)


if __name__=="__main__":main()
