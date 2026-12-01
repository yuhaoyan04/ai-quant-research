"""Disclosure-date eligibility for versioned financial statement inputs."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def next_open_after(values: pd.Series, open_sessions: pd.DatetimeIndex) -> pd.Series:
    """Map a date to the first strictly later session, preserving unknown dates."""
    sessions = open_sessions.normalize()
    if (not len(sessions) or sessions.hasnans or not sessions.is_unique
            or not sessions.is_monotonic_increasing or sessions.tz is not None):
        raise ValueError("Expected a sorted, unique set of local market session dates")
    dates = pd.to_datetime(values, errors="raise").dt.normalize()
    positions = sessions.searchsorted(dates, side="right")
    valid = dates.notna().to_numpy() & (positions < len(sessions))
    result = np.full(len(values), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    result[valid] = sessions.to_numpy(dtype="datetime64[ns]")[positions[valid]]
    return pd.Series(result, index=values.index)


def releases_asof(
    reports: pd.DataFrame, open_sessions: pd.DatetimeIndex, decision_date: date,
) -> pd.DataFrame:
    """Select the latest eligible vintage for each security and fiscal period.

    Announcement dates and same-day vintage ordering come from the source.
    Unverified announcements are excluded. Historical releases remain usable
    before any later corrections become eligible.
    """
    keys = ["security_id", "report_period", "announcement_date", "revision"]
    frame = reports.copy()
    for name in ("report_period", "announcement_date"):
        frame[name] = pd.to_datetime(frame[name], errors="raise").dt.normalize()
    revision = pd.to_numeric(frame["revision"], errors="raise")
    if (frame[["security_id", "report_period", "revision"]].isna().any().any()
            or not np.isfinite(revision).all() or not revision.mod(1).eq(0).all()):
        raise ValueError("Report identity or revision ordering is missing")
    frame["revision"] = revision
    if frame.duplicated(keys).any() or frame["announcement_date"].lt(frame["report_period"]).any():
        raise ValueError("Ambiguous vintage or announcement before the fiscal period end")
    frame["financial_available_date"] = next_open_after(frame["announcement_date"], open_sessions)
    eligible = frame.loc[frame["financial_available_date"].le(pd.Timestamp(decision_date))]
    return eligible.sort_values(keys).drop_duplicates(keys[:2], keep="last").reset_index(drop=True)
