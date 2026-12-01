"""Features use only the completed first bar and prior-session daily statistics."""

import numpy as np
from quant_research.close1d_baselines import daily_slices
from build_close5d_sharpe_scores import ranks

FLOW_NAMES = [
    "first_open_gap",
    "first_body",
    "first_range",
    "first_close_location",
    "first_close_vs_vwap",
    "first_amount_to_prior_adv20",
    "first_log_amount",
    "first_log_shares",
    "first_bar_missing",
]


def first_bar_features(raw, posted_preclose, prior_adv20, dates):
    def ratio(a, b):
        return np.divide(
            a,
            b,
            out=np.full(len(a), np.nan),
            where=np.isfinite(a) & np.isfinite(b) & (b > 0),
        )

    op, hi, lo, cl, qty, amt = [
        raw[c].to_numpy(dtype=float)
        for c in ["open", "high", "low", "close", "shares", "amount"]
    ]
    quote = (
        raw.quote_valid.eq(True).fillna(False).to_numpy(dtype=bool)
        & np.isfinite(cl)
        & (cl > 0)
    )
    traded = (
        quote
        & raw.trades_valid.eq(True).fillna(False).to_numpy(dtype=bool)
        & (qty > 0)
        & (amt > 0)
    )
    vwap = ratio(amt, qty)
    cols = np.column_stack(
        [
            ratio(op, posted_preclose) - 1,
            ratio(cl, op) - 1,
            ratio(hi - lo, posted_preclose),
            ratio(2 * cl - hi - lo, hi - lo),
            ratio(cl, vwap) - 1,
            ratio(amt, prior_adv20),
            np.log1p(np.maximum(amt, 0)),
            np.log1p(np.maximum(qty, 0)),
        ]
    )
    cols[~quote, :4] = np.nan
    cols[~traded, 4:] = np.nan
    flat = quote & np.isfinite(hi) & (hi == lo)
    cols[flat, 3] = 0
    cols[~np.isfinite(cols)] = np.nan
    # Fill against the observable cross section before applying label eligibility.
    for day in daily_slices(dates):
        block = cols[day]
        for c in range(block.shape[1]):
            finite = np.isfinite(block[:, c])
            median = np.median(block[finite, c]) if finite.any() else 0.0
            block[~finite, c] = median
    return np.column_stack([ranks(cols, dates), (~quote).astype(float)])


def rank_with_daily_median(values, dates):
    """Own a writable copy; fill and rank on each observable cross section."""
    result = np.array(values, dtype=float, copy=True)
    result[~np.isfinite(result)] = np.nan
    for day in daily_slices(dates):
        block = result[day]
        for j in range(block.shape[1]):
            valid = np.isfinite(block[:, j])
            block[~valid, j] = np.median(block[valid, j]) if valid.any() else 0.0
    return ranks(result, dates)
