"""Research price contract: raw bars, explicit factor provenance and state annotations.

An end-anchored price is for display and scale-invariant features. It is not an
as-of historical quotation. Never splice unrelated adjustment segments.
"""

import numpy as np
import pandas as pd


def qfq_partition(frame, anchors):
    """Normalize a verified cumulative factor separately in every connected segment.

    anchors: Series indexed by (security_id, adjustment_segment), taken at the
    final observation of that segment. No dividend inference from opening gaps.
    """
    q = frame.copy()
    keys = pd.MultiIndex.from_frame(q[["security_id", "adjustment_segment"]])
    end = anchors.reindex(keys).to_numpy(float)
    if not np.isfinite(end).all() or (end <= 0).any():
        raise ValueError("Every connected price segment needs a positive anchor")
    factor = q.adjustment_scale.to_numpy(float) / end
    if not np.isfinite(factor).all() or (factor <= 0).any():
        raise ValueError("Every connected price segment needs a positive anchor")
    q["qfq_factor"] = factor
    for name in ["open", "high", "low", "close", "mark_close"]:
        q[f"qfq_{name}"] = q[name].to_numpy(float) * factor
    q["adjustment_method"] = "cached_reference_factor_end_normalized"
    status = pd.to_numeric(q.trade_status, errors="coerce")
    q["trading_state"] = np.select(
        [
            status.eq(0).fillna(False).to_numpy(bool),
            status.eq(1).fillna(False).to_numpy(bool),
        ],
        ["suspended", "normal"],
        default="unknown",
    )
    # Delisting is an instrument-lifecycle event, not a guess from the last bar.
    return q


def valuation_factors(rows, ids):
    """Split supplied adjusted returns without using any execution eligibility.

    Missing returns explicitly carry the last known mark. The returned flag
    MUST be recorded and checked against held stocks by the caller. A newly
    acquired security without a known positive mark is rejected by the caller.
    """
    q = rows.set_index("security_id", verify_integrity=True).reindex(ids)
    r = q.reference_proxy_return.to_numpy(float)
    op, cl = q.open.to_numpy(float), q.close.to_numpy(float)
    missing = ~np.isfinite(r)
    valid_bar = np.isfinite(op) & np.isfinite(cl) & (op > 0) & (cl > 0)
    split = valid_bar & ~missing
    intra = np.divide(cl, op, out=np.ones(len(ids)), where=split)
    gross = np.where(missing, 1.0, 1 + r)
    if not np.isfinite(gross).all() or (gross <= 0).any():
        raise ValueError("Invalid supplied price return")
    return gross / intra, intra, missing


def normalize_supplier_bars(raw, adjusted, *, instrument_id, source):
    """Pair provider raw/QFQ bars; never manufacture a factor on missing pairs."""
    cols = ["trade_date", "open", "high", "low", "close", "volume", "amount"]
    a = raw.copy()
    b = adjusted.copy()
    for q in (a, b):
        q["trade_date"] = pd.to_datetime(q.trade_date)
        if q.trade_date.duplicated().any():
            raise ValueError("Duplicate provider day")
        for c in cols[1:]:
            q[c] = pd.to_numeric(q[c], errors="coerce")
    merged = a.merge(
        b[["trade_date", "open", "high", "low", "close"]],
        on="trade_date",
        how="outer",
        suffixes=("", "_qfq"),
        validate="one_to_one",
    )
    merged["qfq_factor"] = merged.close_qfq / merged.close
    good = np.isfinite(merged.qfq_factor) & merged.qfq_factor.gt(0)
    merged.loc[~good, "qfq_factor"] = np.nan
    for c in ["open", "high", "low", "close"]:
        # Preserve the provider's adjusted OHLC rather than reconstructing all
        # four fields from a rounded close/close ratio.
        merged[f"qfq_{c}"] = merged.pop(c + "_qfq")
    merged["instrument_id"] = instrument_id
    merged["source"] = source
    merged["factor_status"] = np.where(good, "paired_provider_qfq", "unpaired")
    # No bar or zero volume alone does not prove a suspension.
    status = pd.to_numeric(
        merged.get("tradestatus", pd.Series(np.nan, index=merged.index)),
        errors="coerce",
    )
    observed = merged.volume.gt(0) & merged.close.gt(0)
    merged["trading_state"] = np.select(
        [status.eq(0), status.eq(1) | (status.isna() & observed)],
        ["suspended", "normal"],
        default="unknown",
    )
    merged["state_source"] = np.where(
        status.notna(),
        "provider_tradestatus",
        np.where(observed, "positive_volume_bar", "unresolved"),
    )
    return merged.sort_values("trade_date")


def lifecycle_state(instrument_ids, day, out_dates):
    """Use that day's instrument alias, never the stable ID's old ticker end-date."""
    ending = pd.to_datetime(pd.Series(instrument_ids).map(out_dates), errors="coerce")
    return ending.notna() & ending.le(pd.Timestamp(day))


def listed_history(frame, code, listing_date=None):
    """Exclude pre-listing/OTC history without discarding its archived raw response."""
    start = pd.to_datetime(listing_date, errors="coerce")
    if code.startswith("bj."):
        start = (
            max(start, pd.Timestamp("2021-11-15"))
            if pd.notna(start)
            else pd.Timestamp("2021-11-15")
        )
    return (
        frame.loc[frame.trade_date.ge(start)].copy()
        if pd.notna(start)
        else frame.copy()
    )
