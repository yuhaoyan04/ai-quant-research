"""Attach new clock-consistent targets to the immutable daily factor rows.

This materialized candidate preserves factor values and never fills missing Y.
The source-quality block is retained; it cannot be promoted as repaired data.
"""

import json
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_execution_timeline_v47"
SOURCE = ROOT / "data/processed/a_share_repaired_research_v24"


def run():
    m = json.loads((P / "manifest.json").read_text())
    assert not m["holdout_accessed"] and m["research_end_exclusive"] == "2025-01-01"
    assert m["timeline_source_sha256"] == digest(
        ROOT / "src/quant_research/execution_timeline.py"
    )
    factors = json.loads((SOURCE / "manifest.json").read_text())["factor_columns"]
    meta = [
        "security_id",
        "instrument_id",
        "trade_date",
        "available_date",
        "observed_trade",
        "canonical_security_day",
        "is_st",
        "trade_status",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "qfq_log_scale",
        "qfq_segment_start_session",
    ]
    parts = {}
    for year in range(2010, 2025):
        source = SOURCE / f"daily/year={year}/data.parquet"
        raw = pd.read_parquet(source, columns=[*meta, *factors])
        raw.trade_date = pd.to_datetime(raw.trade_date).astype("datetime64[ns]")
        labelpath = P / m["partitions"][str(year)]["path"]
        assert digest(labelpath) == m["partitions"][str(year)]["sha256"]
        labels = pd.read_parquet(labelpath)
        joined = raw.merge(
            labels,
            on=["security_id", "trade_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        assert joined["_merge"].eq(
            "both"
        ).all() and joined.trade_date.max() < pd.Timestamp("2025-01-01")
        joined = joined.drop(columns="_merge")
        dest = P / f"daily/year={year}/data.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        joined.to_parquet(dest, index=False)
        parts[str(year)] = dict(
            rows=len(joined),
            path=str(dest.relative_to(P)),
            sha256=digest(dest),
            source_sha256=digest(source),
        )
        print("Daily candidate joined", year, len(joined), flush=True)
    write_json(
        P / "daily_manifest.json",
        dict(
            protocol="scheduled_daily_candidate_v47",
            rows=sum(x["rows"] for x in parts.values()),
            partitions=parts,
            input_columns=factors,
            feature_values_changed=False,
            targets_imputed=False,
            same_day_return_components_are_features=False,
            labels_manifest_sha256=digest(P / "manifest.json"),
            source_quality_passed=False,
            production_approved=False,
            holdout_accessed=False,
            note="Timing/label integration candidate only. v46 status/action repair must propagate to factor inputs before model/backtest promotion. Input whitelist excludes labels, returns and future dates.",
        ),
    )


if __name__ == "__main__":
    run()
