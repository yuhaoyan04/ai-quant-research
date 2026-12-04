"""Corroborate nontrading-status conflicts and isolate false adjustment links.

Produces a proposed repair overlay, never mutates a frozen research artifact.
Positive daily volume alone is not treated as proof of tradability.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_report_review_v46"
BASE = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"


def run():
    cols = [
        "security_id",
        "instrument_id",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "trade_status",
        "observed_trade",
        "canonical_security_day",
        "qfq_status",
        "qfq_history_multiplier",
        "qfq_segment_start_session",
    ]
    all_rows, inputs = [], {}
    for year in range(2010, 2025):
        file = (
            ROOT
            / f"data/processed/a_share_repaired_research_v24/daily/year={year}/data.parquet"
        )
        f = pd.read_parquet(file, columns=cols)
        all_rows.append(f.loc[f.canonical_security_day])
        inputs[str(file.relative_to(ROOT))] = digest(file)
    d = pd.concat(all_rows, ignore_index=True).sort_values(
        ["security_id", "trade_date"]
    )
    d.trade_date = pd.to_datetime(d.trade_date).astype("datetime64[ns]")
    assert d.trade_date.max() < pd.Timestamp("2025-01-01")
    physical = (
        d.volume.gt(0)
        & d.amount.gt(0)
        & d.low.gt(0)
        & d.low.le(d.high)
        & d.close.between(d.low, d.high)
    )
    conflict = d.loc[physical & ~d.observed_trade].copy()
    indexes = pd.read_parquet(
        BASE / "security_days.parquet",
        filters=[("trade_date", "<", pd.Timestamp("2025-01-01"))],
    )
    indexes.trade_date = pd.to_datetime(indexes.trade_date).astype("datetime64[ns]")
    evidence = conflict.merge(
        indexes, on=["instrument_id", "trade_date"], how="left", validate="one_to_one"
    )
    manifest = json.loads((BASE / "manifest.json").read_text())
    rows = []
    for part, group in evidence.dropna(subset=["bar_partition"]).groupby(
        "bar_partition"
    ):
        path = BASE / manifest["bar_partitions"][str(int(part))]["path"]
        # Filter before materialization: no reserved-period bars, including schema probes.
        bars = pd.read_parquet(
            path, filters=[("trade_date", "<", pd.Timestamp("2025-01-01"))]
        )
        for row in group.itertuples():
            b = bars.loc[
                (bars.instrument_id == row.instrument_id)
                & (pd.to_datetime(bars.trade_date) == row.trade_date)
            ]
            if not len(b):
                continue
            volume = "shares" if "shares" in b else "volume"
            active = b.loc[b[volume].gt(0) & b.amount.gt(0)]
            if not len(active):
                continue
            last = (
                active.sort_values("bar_time" if "bar_time" in active else "timestamp")
                if ("bar_time" in active or "timestamp" in active)
                else active
            )
            rows.append(
                dict(
                    security_id=row.security_id,
                    instrument_id=row.instrument_id,
                    trade_date=row.trade_date,
                    positive_bars=len(active),
                    minute_shares=float(active[volume].sum()),
                    minute_amount=float(active.amount.sum()),
                    minute_last_close=float(last.close.iloc[-1]),
                    minute_low=float(active.low.min()),
                    minute_high=float(active.high.max()),
                    bar_source_sha256=digest(path),
                )
            )
    # Frozen five-minute acceptance used the faulty daily status and can omit
    # precisely these dates. Query the unfiltered source archive as well.
    already = {(r["instrument_id"], r["trade_date"]) for r in rows}
    for row in conflict.itertuples():
        if (row.instrument_id, row.trade_date) in already:
            continue
        ex, code = row.instrument_id.split(".")
        path = (
            ROOT
            / f"data/a_share_full/minute_open_archive_v1/data/stock_1m/{ex.upper()}/{code}.parquet"
        )
        if not path.exists():
            continue
        bars = pd.read_parquet(
            path,
            filters=[
                ("timestamp", ">=", row.trade_date),
                ("timestamp", "<", row.trade_date + pd.Timedelta(days=1)),
            ],
        )
        active = bars.loc[bars.volume.gt(0) & bars.turnover.gt(0)].sort_values(
            "timestamp"
        )
        if not len(active):
            continue
        rows.append(
            dict(
                security_id=row.security_id,
                instrument_id=row.instrument_id,
                trade_date=row.trade_date,
                positive_bars=len(active),
                minute_shares=np.nan,
                minute_amount=float(active.turnover.sum()),
                minute_last_close=float(active.close.iloc[-1]),
                minute_low=float(active.low.min()),
                minute_high=float(active.high.max()),
                bar_source_sha256=digest(path),
            )
        )
    corroboration = pd.DataFrame(
        rows,
        columns=[
            "security_id",
            "instrument_id",
            "trade_date",
            "positive_bars",
            "minute_shares",
            "minute_amount",
            "minute_last_close",
            "minute_low",
            "minute_high",
            "bar_source_sha256",
        ],
    )
    evidence = evidence.merge(
        corroboration,
        on=["security_id", "instrument_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    evidence["minute_close_agrees"] = (
        evidence.minute_last_close.sub(evidence.close).abs().le(0.010001)
    )
    evidence["minute_range_agrees"] = evidence.minute_low.sub(evidence.low).abs().le(
        0.010001
    ) & evidence.minute_high.sub(evidence.high).abs().le(0.010001)
    evidence["repair_supported"] = (
        evidence.positive_bars.gt(0)
        & evidence.minute_close_agrees
        & evidence.minute_range_agrees
    )
    evidence.to_csv(P / "trade_status_conflicts.csv", index=False)
    approved = evidence.loc[
        evidence.repair_supported, ["security_id", "trade_date"]
    ].assign(repaired=True)
    d = d.merge(
        approved, on=["security_id", "trade_date"], how="left", validate="one_to_one"
    )
    d["repaired_observed"] = d.observed_trade | d.repaired.eq(True)
    traded = d.loc[d.repaired_observed].copy()
    traded["repaired_previous_close"] = traded.groupby(
        "security_id", sort=False
    ).close.shift()
    traded["repaired_reference_ratio"] = (
        traded.pre_close / traded.repaired_previous_close
    )
    change = traded.qfq_status.eq("linked") & traded.qfq_history_multiplier.sub(
        traded.repaired_reference_ratio
    ).abs().gt(1e-10)
    repairs = traded.loc[change].copy()
    repairs.to_csv(P / "false_adjustment_link_repairs.csv", index=False)
    # Write an explicit quarantine/promotion decision; no silent alteration of old fits/NAV.
    write_json(
        P / "trade_status_audit.json",
        dict(
            conflict_days=len(evidence),
            minute_corroborated_days=int(evidence.repair_supported.sum()),
            changed_old_adjustment_links=len(repairs),
            source_sha256=digest(Path(__file__)),
            inputs=inputs,
            holdout_accessed=False,
            original_datasets_modified=False,
            promotion_passed=False,
            required_next_step="Rebuild point-in-time eligibility, adjustment segments, daily/minute factors, labels and accounts in a new version; frozen results remain conditional.",
            files={
                f: digest(P / f)
                for f in [
                    "trade_status_conflicts.csv",
                    "false_adjustment_link_repairs.csv",
                ]
            },
        ),
    )
    print(
        evidence[
            [
                "instrument_id",
                "trade_date",
                "close",
                "minute_last_close",
                "repair_supported",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("Changed old adjustment links:", len(repairs), flush=True)


if __name__ == "__main__":
    run()
