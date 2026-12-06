"""Repair a confirmed 2,000-row legacy truncation using bounded annual calls.

Raw responses and requests are archived separately; no frozen data or model
results are promoted by this collector. Every requested date precedes 2025.
"""

from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
import time

import pandas as pd

from quant_research.ingest import ROOT
from quant_research.providers.baostock import BaoStockProvider
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


OUT = ROOT / "data/processed/a_share_actions_v59/daily_repair"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_path = ROOT / "data/processed/a_share_audited_research_v54/history.parquet"
    frames = []
    with redirect_stdout(io.StringIO()):
        with BaoStockProvider(socket_timeout_seconds=20, max_attempts=2) as provider:
            for year in range(2006, 2025):
                path = OUT / f"sh.600387_{year}.parquet"
                request = dict(code="sh.600387", start=f"{year}-01-01",
                               end=f"{year}-12-31", frequency="d", adjustflag="3")
                if not path.exists():
                    time.sleep(.6)
                    frame = provider.daily_bars(request["code"], request["start"], request["end"])
                    assert len(frame) and len(frame) < 300
                    assert frame.trade_date.between(request["start"], request["end"]).all()
                    assert frame.instrument_id.eq(request["code"]).all()
                    assert not frame.duplicated(["instrument_id", "trade_date"]).any()
                    frame.to_parquet(path, index=False)
                    write_json(path.with_suffix(".json"), dict(
                        source="BaoStock query_history_k_data_plus", request=request,
                        rows=len(frame), sha256=digest(path),
                        downloaded_at=datetime.now(timezone.utc).isoformat(),
                        holdout_outcomes_accessed=False))
                frames.append(pd.read_parquet(path))
    combined = pd.concat(frames, ignore_index=True).sort_values("trade_date")
    assert combined.adjustflag.eq("3").all() and combined.trade_date.max() < "2025-01-01"
    old = pd.read_parquet(old_path, columns=["instrument_id", "trade_date", "close"],
                          filters=[("instrument_id", "=", "sh.600387")])
    old.trade_date = old.trade_date.dt.strftime("%Y-%m-%d")
    match = combined.merge(old, on=["instrument_id", "trade_date"], suffixes=("_new", "_old"))
    assert len(match) == len(old)
    active = pd.to_numeric(match.close_new, errors="coerce").gt(0) & match.close_old.gt(0)
    assert (pd.to_numeric(match.loc[active, "close_new"]) - match.loc[active, "close_old"]).abs().le(.00001).all()
    combined.to_parquet(OUT / "sh.600387_2006_2024.parquet", index=False)
    write_json(OUT / "collection.json", dict(
        status="RAW_REPAIR_COLLECTED_NOT_PROMOTED", instrument_id="sh.600387",
        old_rows=len(old), new_rows=len(combined), added_rows=len(combined)-len(old),
        old_end=old.trade_date.max(), new_end=combined.trade_date.max(),
        overlapping_close_values_agree=True, holdout_outcomes_accessed=False,
        files={str(p.relative_to(ROOT)): digest(p) for p in OUT.glob("*.parquet")},
        source_sha256=digest(__file__), parent_history_sha256=digest(old_path),
        promotion_requires_factor_label_and_model_rebuild=True,
    ))
    print("Legacy daily truncation repair", len(old), "->", len(combined), flush=True)


if __name__ == "__main__":
    main()
