"""Distinguish archived alternative bars from the selected stock-day dataset."""
import json
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from quant_research.full_market_minute_view import FullMarketMinuteView

P=ROOT/"data/processed/a_share_full_rebuild_v60"
DATA=ROOT/"data/processed/a_share_audited_research_v60"


def main():
    base=ROOT/"data/processed/a_share_research_20060104_20261125_v1/five_minute"
    idx=pd.read_parquet(base/"security_days.parquet",columns=["instrument_id","trade_date","bar_partition"],filters=[("trade_date","<",pd.Timestamp("2025-01-01"))])
    assert not idx.duplicated(["instrument_id","trade_date"]).any(),"Active source selection must be unambiguous"
    bad=pd.read_parquet(P/"minute_audit/price_quantity_conflicts.parquet")
    joined=bad.merge(idx,on=["instrument_id","trade_date"],how="left",validate="many_to_one")
    selected=joined.parent_part.astype(int).eq(joined.bar_partition)
    joined["selected_parent_source"]=selected
    view=FullMarketMinuteView(DATA,ROOT)
    checks=[]
    for (code,day),g in joined.groupby(["instrument_id","trade_date"]):
        if g.bar_partition.isna().all():
            for row in g.itertuples():
                checks.append(dict(instrument_id=code,trade_date=day,timestamp=row.timestamp,
                    bad_archive_part=int(row.parent_part),selected_part=None,bad_archive_is_selected=False,
                    archive_close=float(row.close),effective_raw_close=None,effective_quote_valid=False,
                    effective_trades_valid=False,selection_status="NO_ACTIVE_STOCK_DAY"))
            continue
        f=view.day(code,day).set_index("timestamp")
        for row in g.itertuples():
            r=f.loc[row.timestamp]
            if row.selected_parent_source: assert not r.trades_valid
            checks.append(dict(instrument_id=code,trade_date=day,timestamp=row.timestamp,
                bad_archive_part=int(row.parent_part),selected_part=int(row.bar_partition),
                bad_archive_is_selected=bool(row.selected_parent_source),archive_close=float(row.close),
                effective_raw_close=float(r.close),effective_quote_valid=bool(r.quote_valid),effective_trades_valid=bool(r.trades_valid),
                selection_status="SELECTED_BAD_BAR_QUARANTINED" if row.selected_parent_source else "ALTERNATIVE_ARCHIVE_NOT_SELECTED"))
    pd.DataFrame(checks).to_parquet(P/"minute_audit/effective_conflict_selection.parquet",index=False)
    freeze_plan(P/"minute_selection_acceptance.json",dict(status="ACTIVE_INDEX_UNIQUE_AND_ARCHIVED_CONFLICTS_TRACED",active_research_stock_days=len(idx),
        archived_conflicting_rows=len(bad),selected_conflicting_rows=int(selected.sum()),
        alternative_archive_rows_not_selected=int((~selected&joined.bar_partition.notna()).sum()),
        archive_conflicts_without_active_stock_day=int(joined.bar_partition.isna().sum()),
        all_selected_conflicts_unusable_for_trade=True,active_index_sha256=digest(base/"security_days.parquet"),
        evidence_sha256=digest(P/"minute_audit/effective_conflict_selection.parquet"),source_sha256=digest(__file__),holdout_accessed=False))
    print("Minute source-selection audit",len(idx),"days",int(selected.sum()),"selected conflicts",flush=True)


if __name__=="__main__":main()
