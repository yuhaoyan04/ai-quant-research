"""Separate corporate-reference changes from ordinary overnight price gaps."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

CFG = yaml.safe_load((ROOT / "config/report_review_v46.yaml").read_text())
P = ROOT / CFG["output"]
COLS = [
    "security_id",
    "instrument_id",
    "trade_date",
    "open",
    "close",
    "pre_close",
    "observed_trade",
    "canonical_security_day",
    "qfq_status",
    "qfq_history_multiplier",
    "qfq_log_scale",
    "qfq_segment_start_session",
]


def load_daily():
    files = []
    frames = []
    for year in range(2006, 2025):
        root = (
            "daily_qfq_rebuilt_v1" if year < 2010 else "a_share_repaired_research_v24"
        )
        file = ROOT / f"data/processed/{root}/daily/year={year}/data.parquet"
        frame = pd.read_parquet(file, columns=COLS)
        frame = frame.loc[frame.observed_trade & frame.canonical_security_day].copy()
        frames.append(frame)
        files.append(file)
    f = pd.concat(frames, ignore_index=True)
    f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    if f.trade_date.max() >= pd.Timestamp(CFG["research_end_exclusive"]):
        raise ValueError("Reserved outcome access")
    if f.duplicated(["security_id", "trade_date"]).any():
        raise ValueError("Nonunique observed securities")
    return f, files


def run():
    P.mkdir(parents=True, exist_ok=True)
    f, files = load_daily()
    event_path = ROOT / "data/a_share_full/adjustment_events.parquet"
    e = pd.read_parquet(event_path, filters=[("effective_date", "<", "2025-01-01")])
    e.effective_date = pd.to_datetime(e.effective_date).astype("datetime64[ns]")
    e = e.sort_values(["effective_date", "instrument_id"])
    if e.duplicated(["instrument_id", "effective_date"]).any():
        raise ValueError("Ambiguous vendor factor date")
    e = e.rename(columns={"effective_date": "vendor_effective_date"})
    merged = pd.merge_asof(
        f.sort_values("trade_date"),
        e[["instrument_id", "vendor_effective_date", "backward_adjustment_factor"]],
        left_on="trade_date",
        right_on="vendor_effective_date",
        by="instrument_id",
        direction="backward",
    )
    merged = merged.sort_values(["security_id", "trade_date"], kind="stable")
    group = merged.groupby("security_id", sort=False)
    merged["previous_observed_date"] = group.trade_date.shift(1)
    merged["previous_close"] = group.close.shift(1)
    merged["previous_instrument"] = group.instrument_id.shift(1)
    merged["previous_vendor_back"] = group.backward_adjustment_factor.shift(1)
    merged["reference_ratio"] = merged.pre_close / merged.previous_close
    merged["vendor_ratio"] = (
        merged.previous_vendor_back / merged.backward_adjustment_factor
    )
    linked = merged.qfq_status.eq("linked")
    same_code = merged.instrument_id.eq(merged.previous_instrument)
    has_factor = (
        np.isfinite(merged.vendor_ratio) & merged.vendor_ratio.gt(0) & same_code
    )
    merged["reference_change"] = linked & merged.reference_ratio.sub(1).abs().gt(1e-10)
    merged["vendor_change"] = has_factor & merged.vendor_ratio.sub(1).abs().gt(1e-10)
    merged["reference_price_gap"] = merged.pre_close - merged.previous_close
    merged["implied_reference_error"] = (
        merged.pre_close - merged.previous_close * merged.vendor_ratio
    )
    tol = (
        CFG["price_tolerance_cny"]
        + CFG["vendor_factor_relative_tolerance"] * merged.previous_close.abs()
    )
    merged["vendor_price_agreement"] = (
        has_factor & merged.implied_reference_error.abs().le(tol)
    )
    merged["open_gap"] = merged.open / merged.previous_close - 1
    merged["overnight_vs_reference"] = merged.open / merged.pre_close - 1
    merged["audit_status"] = "no_reference_change"
    changed = merged.reference_change
    merged.loc[changed & ~same_code, "audit_status"] = "instrument_changed"
    merged.loc[changed & same_code & ~has_factor, "audit_status"] = (
        "missing_vendor_factor"
    )
    merged.loc[
        changed & has_factor & merged.vendor_change & merged.vendor_price_agreement,
        "audit_status",
    ] = "vendor_event_and_ratio_match"
    merged.loc[
        changed & has_factor & merged.vendor_change & ~merged.vendor_price_agreement,
        "audit_status",
    ] = "vendor_event_ratio_mismatch"
    merged.loc[
        changed
        & has_factor
        & ~merged.vendor_change
        & merged.reference_price_gap.abs().le(tol),
        "audit_status",
    ] = "small_reference_rounding"
    merged.loc[
        changed
        & has_factor
        & ~merged.vendor_change
        & merged.reference_price_gap.abs().gt(tol),
        "audit_status",
    ] = "unconfirmed_reference_change"
    np.testing.assert_allclose(
        merged.loc[linked, "reference_ratio"],
        merged.loc[linked, "qfq_history_multiplier"],
        rtol=1e-12,
        atol=1e-12,
    )
    candidates = merged.loc[changed | (linked & merged.vendor_change)].copy()
    keep = [
        "security_id",
        "instrument_id",
        "trade_date",
        "previous_observed_date",
        "previous_close",
        "pre_close",
        "open",
        "close",
        "reference_ratio",
        "vendor_ratio",
        "vendor_effective_date",
        "reference_price_gap",
        "implied_reference_error",
        "open_gap",
        "overnight_vs_reference",
        "audit_status",
        "qfq_history_multiplier",
    ]
    candidates[keep].to_csv(P / "adjustment_candidates.csv", index=False)
    counts = (
        candidates.groupby("audit_status", dropna=False)
        .size()
        .rename("security_days")
        .reset_index()
    )
    counts.to_csv(P / "adjustment_status_counts.csv", index=False)
    ordinary = merged.loc[
        linked
        & has_factor
        & ~merged.vendor_change
        & ~merged.reference_change
        & merged.open_gap.abs().gt(0.05)
    ].copy()
    ordinary[keep].nlargest(30, "open_gap").to_csv(
        P / "ordinary_positive_gap_examples.csv", index=False
    )
    ordinary[keep].nsmallest(30, "open_gap").to_csv(
        P / "ordinary_negative_gap_examples.csv", index=False
    )
    moutai = merged.loc[merged.instrument_id.eq("sh.600519")].copy()
    moutai.to_parquet(P / "moutai_full_research_history.parquet", index=False)
    summaries = dict(
        rows=len(merged),
        linked=int(linked.sum()),
        reference_changes=int(changed.sum()),
        vendor_factor_coverage_linked=float(has_factor[linked].mean()),
        candidate_status_counts=counts.set_index(
            "audit_status"
        ).security_days.to_dict(),
        ordinary_gap_over5pct_without_adjustment=len(ordinary),
        open_price_used_in_adjustment=False,
        holdout_accessed=False,
        corporate_announcements_fully_verified=False,
        input_sha256={
            str(p.relative_to(ROOT)): digest(p) for p in [*files, event_path]
        },
        source_sha256=digest(Path(__file__)),
        files={
            n: digest(P / n)
            for n in [
                "adjustment_candidates.csv",
                "adjustment_status_counts.csv",
                "ordinary_positive_gap_examples.csv",
                "ordinary_negative_gap_examples.csv",
                "moutai_full_research_history.parquet",
            ]
        },
    )
    write_json(P / "adjustment_audit.json", summaries)
    print(counts.to_string(index=False), flush=True)
    print("Ordinary >5% opening gaps preserved:", len(ordinary), flush=True)


if __name__ == "__main__":
    run()
