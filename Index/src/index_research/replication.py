"""Reference-return index drift between dated historical basket anchors."""

import numpy as np


def drift_weights(weights, returns):
    weights = np.asarray(weights, float)
    returns = np.asarray(returns, float)
    if (
        weights.shape != returns.shape
        or not np.isfinite(weights).all()
        or not np.isfinite(returns).all()
    ):
        raise ValueError("Complete aligned weights and returns required")
    if (weights < 0).any() or abs(weights.sum() - 1) > 1e-8 or (returns <= -1).any():
        raise ValueError("Invalid index weights or returns")
    gross = weights * (1 + returns)
    value = float(gross.sum())
    return value - 1, gross / value
