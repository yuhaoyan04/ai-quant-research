"""Causal temporal smoothing of a daily cross-sectional prediction rank."""

import numpy as np
import pandas as pd


def causal_rank_smooth(values, dates, securities, weights=(0.6, 0.3, 0.1)):
    values = np.asarray(values, dtype=float)
    dates = np.asarray(dates, dtype="datetime64[D]")
    securities = np.asarray(securities)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or len(values) != len(dates) or len(values) != len(securities):
        raise ValueError("Aligned one-dimensional signal keys required")
    if (
        len(weights) != 3
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights[0] <= 0
    ):
        raise ValueError(
            "Three nonnegative weights and positive current weight required"
        )
    if (
        not np.isfinite(values).all()
        or np.isnat(dates).any()
        or (dates[1:] < dates[:-1]).any()
    ):
        raise ValueError("Finite scores in chronological session order required")
    frame = pd.DataFrame(
        {
            "security": securities,
            "session": np.unique(dates, return_inverse=True)[1],
            "value": values,
        }
    )
    if frame.duplicated(["security", "session"]).any():
        raise ValueError("Duplicate security/session")
    total = weights[0] * values
    denominator = np.full(len(values), weights[0])
    grouped = frame.groupby("security", sort=False)
    for offset in (1, 2):
        prior = grouped[["session", "value"]].shift(offset)
        gap = (frame.session - prior.session).to_numpy()
        weight = np.select([gap == 1, gap == 2], [weights[1], weights[2]], default=0.0)
        total += weight * prior.value.fillna(0).to_numpy()
        denominator += weight
    return total / denominator
