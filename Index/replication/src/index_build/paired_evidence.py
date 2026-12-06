"""Sensitivity diagnostics for aligned, already-observed net daily returns."""

import numpy as np
import pandas as pd


def paired_sensitivity(portfolio: pd.Series, reference: pd.Series, *, blocks=(10, 20, 40), draws=4000):
    if (not portfolio.index.equals(reference.index) or not portfolio.index.is_unique
            or not portfolio.index.is_monotonic_increasing or not blocks or draws < 1
            or any(n < 1 or n > len(portfolio) for n in blocks)):
        raise ValueError("Aligned ordered sessions and valid block lengths are required")
    a, b = portfolio.to_numpy(dtype=float), reference.to_numpy(dtype=float)
    if not np.isfinite([a, b]).all() or min(a.min(), b.min()) <= -1 or len(a) < 2:
        raise ValueError("Finite net returns above minus one are required")
    excess = a - b
    log_gap = np.log1p(a) - np.log1p(b)
    std = excess.std(ddof=1)
    if std == 0:
        raise ValueError("Information ratio requires nonzero active volatility")
    ordered = np.sort(log_gap[log_gap > 0])
    top5 = ordered[-5:].sum()
    rows = []
    for length in blocks:
        rng = np.random.default_rng(852)
        starts = rng.integers(len(a), size=(draws, (len(a) + length - 1) // length))
        sample = ((starts[:, :, None] + np.arange(length)) % len(a)).reshape(draws, -1)[:, :len(a)]
        ir = excess[sample]
        sd = ir.std(axis=1, ddof=1)
        ratios = np.sqrt(252) * ir[sd > 0].mean(axis=1) / sd[sd > 0]
        if not len(ratios):
            raise ValueError("All bootstrap draws have zero active volatility")
        ir_low, ir_high = np.quantile(ratios, [.025, .975])
        gap_low, gap_high = np.expm1(252 * np.quantile(log_gap[sample].mean(axis=1), [.025, .975]))
        rows.append({
            "block_sessions": length, "bootstrap_draws": draws, "valid_ir_draws": len(ratios),
            "sessions": len(a), "active_sharpe": np.sqrt(252) * excess.mean() / std,
            "annual_te": np.sqrt(252) * std, "annual_geometric_excess": np.expm1(252 * log_gap.mean()),
            "ir_low": ir_low, "ir_high": ir_high, "net_low": gap_low, "net_high": gap_high,
            "top5_share_of_positive_log_excess": top5 / ordered.sum() if len(ordered) else 0.,
            "annual_excess_neutralize_top5": np.expm1(252 * (log_gap.sum() - top5) / len(a)),
        })
    return pd.DataFrame(rows)
