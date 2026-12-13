"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
from . import reference as quotes


def adjust_year(frame, previous, calendar_offset):
    frame = frame.sort_values(["security_id", "trade_date"], ignore_index=True).copy()
    keys = frame.security_id
    calendar = pd.Index(frame.trade_date.unique()).sort_values()
    session = pd.Series(
        calendar.get_indexer(frame.trade_date) + calendar_offset, index=frame.index
    )
    first = ~keys.duplicated()
    prev = frame.mark_close.groupby(keys, sort=False).shift()
    prev_session = session.groupby(keys, sort=False).shift()
    if not previous.empty:
        prev.loc[first] = keys[first].map(previous.mark_close)
        prev_session.loc[first] = keys[first].map(previous.session).astype(float)
    gap = prev_session.notna() & session.ne(prev_session + 1)
    gross = quotes.reference_gross(frame, prev, gap)
    unknown = gross.isna()
    anchor = prev.isna() | gap | unknown
    old_segment = (
        keys.map(previous.adjustment_segment).astype(float).fillna(0).astype("int32")
    )
    segment = anchor.groupby(keys, sort=False).cumsum().astype("int32") + old_segment
    has_reference = np.isfinite(frame.pre_close) & frame.pre_close.gt(0)
    factor = pd.Series(1.0, index=frame.index)
    link = ~anchor & has_reference & (frame.observed_trade | frame.mark_close.ne(prev))
    factor.loc[link] = prev[link] / frame.pre_close[link]
    carry = first & ~anchor
    factor.loc[carry] *= keys[carry].map(previous.adjustment_scale).astype(float)
    scale = factor.groupby([keys, segment], sort=False).cumprod()
    frame["adjustment_segment"] = segment
    frame["adjustment_scale"] = scale
    frame["reference_proxy_return"] = gross - 1
    frame["adjustment_linked"] = ~anchor
    frame["adjustment_status"] = np.select(
        [
            gap,
            prev_session.isna() & unknown,
            prev_session.isna(),
            unknown,
            ~frame.observed_trade,
        ],
        [
            "calendar_gap_anchor",
            "first_without_comparison",
            "first_with_reference",
            "unknown_comparison_anchor",
            "nontrade_valuation",
        ],
        default="observed_reference",
    )
    for column in ["open", "high", "low", "close"]:
        frame[f"adjusted_{column}"] = (
            frame[column].where(frame.execution_eligible) * scale
        )
    frame["adjusted_mark_close"] = frame.mark_close * scale
    # Independent recurrence check, including the previous year's final adjusted mark.
    prev_adjusted = frame.adjusted_mark_close.groupby(keys, sort=False).shift()
    prev_adjusted.loc[first] = (
        keys[first].map(previous.adjusted_mark_close).astype(float)
    )
    linked = ~anchor
    if (
        not np.isfinite(scale).all()
        or not scale.gt(0).all()
        or not np.allclose(
            frame.adjusted_mark_close[linked],
            prev_adjusted[linked] * gross[linked],
            rtol=1e-12,
            atol=1e-12,
        )
    ):
        raise ValueError("Adjustment scale continuity check failed")
    final = ~keys.duplicated(keep="last")
    end = frame.loc[
        final,
        [
            "security_id",
            "mark_close",
            "adjustment_segment",
            "adjustment_scale",
            "adjusted_mark_close",
        ],
    ].set_index("security_id")
    end["session"] = session[final].to_numpy()
    remaining = previous.loc[~previous.index.isin(end.index)]
    if not remaining.empty:
        end = pd.concat([remaining, end])
    return frame, end, len(calendar)
