"""Common circular-block bootstrap intervals for an archived strategy family."""

import numpy as np
import pandas as pd


def simultaneous_sharpe_intervals(returns: pd.DataFrame, draws=2000, block_length=60):
    values = returns.to_numpy(dtype=float)
    n, k = values.shape
    if n < block_length or not np.isfinite(values).all():
        raise ValueError("Complete synchronized daily returns required")
    blocks, rest = divmod(n, block_length)
    starts = np.random.default_rng(42).integers(n, size=(draws, blocks + bool(rest)))
    doubled = np.vstack([values, values])
    sums = np.vstack([np.zeros((1, k)), doubled]).cumsum(axis=0)
    squares = np.vstack([np.zeros((1, k)), doubled * doubled]).cumsum(axis=0)

    def total(cumulative):
        out = (
            cumulative[starts[:, :blocks] + block_length]
            - cumulative[starts[:, :blocks]]
        ).sum(axis=1)
        if rest:
            out += cumulative[starts[:, -1] + rest] - cumulative[starts[:, -1]]
        return out

    mean = total(sums) / n
    variance = np.maximum((total(squares) - n * mean * mean) / (n - 1), 0)
    sampled = np.divide(
        mean * np.sqrt(252),
        np.sqrt(variance),
        out=np.zeros_like(mean),
        where=variance > 0,
    )
    observed = values.mean(axis=0) * np.sqrt(252) / values.std(axis=0, ddof=1)
    error = sampled - observed
    scale = error.std(axis=0, ddof=1)
    z = np.divide(error, scale, out=np.zeros_like(error), where=scale > 0)
    critical = np.quantile(z.max(axis=1), 0.95)
    return pd.DataFrame(
        {
            "sharpe": observed,
            "bootstrap_std": scale,
            "pointwise_lower95": np.quantile(sampled, 0.05, axis=0),
            "simultaneous_lower95": observed - critical * scale,
        },
        index=returns.columns,
    )
