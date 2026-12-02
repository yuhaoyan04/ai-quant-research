"""As-of monthly low-rank risk snapshots and feasible one-line risk projection."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


def pca_snapshot(
    returns,
    *,
    components=5,
    low_rank_weight=0.5,
    minimum_history=96,
    diagonal_floor=0.0001,
    fallback=0.0009
):
    r = np.asarray(returns, float)
    if r.ndim != 2 or len(r) < components + 2 or not 0 <= low_rank_weight <= 1:
        raise ValueError("Historical return matrix required")
    market = np.nanmedian(r, axis=1)
    if not np.isfinite(market).all():
        raise ValueError("Risk history has no contemporaneous market proxy")
    observed = np.isfinite(r)
    valid = observed.sum(axis=0) >= minimum_history
    loadings = np.zeros((r.shape[1], components))
    diagonal = np.full(r.shape[1], fallback)
    if valid.any():
        x = np.where(observed[:, valid], r[:, valid], market[:, None])
        x -= x.mean(axis=0)
        gram = x @ x.T / (len(x) - 1)
        values, vectors = np.linalg.eigh(gram)
        u = vectors[:, np.argsort(values)[-components:][::-1]]
        b = x.T @ u / np.sqrt(len(x) - 1)
        loadings[valid] = np.sqrt(low_rank_weight) * b
        variance = np.sum(x * x, axis=0) / (len(x) - 1)
        diagonal[valid] = np.maximum(
            variance - low_rank_weight * np.sum(b * b, axis=1), diagonal_floor
        )
    return loadings, diagonal, valid


@dataclass
class StatisticalRisk:
    dates: np.ndarray
    names: pd.Index
    loadings: np.ndarray
    diagonal: np.ndarray

    def at(self, signal, names):
        row = np.searchsorted(self.dates, np.datetime64(signal), side="right") - 1
        if row < 0:
            raise ValueError("No matured statistical risk snapshot")
        ix = self.names.get_indexer(names)
        ok = ix >= 0
        take = np.maximum(ix, 0)
        b = self.loadings[row, take].astype(float).copy()
        d = self.diagonal[row, take].astype(float).copy()
        b[~ok] = 0
        d[~ok] = 0.0009
        if not np.isfinite(b).all() or not np.isfinite(d).all() or (d <= 0).any():
            raise ValueError("Invalid statistical risk inputs")
        return b, d, self.dates[row]


def read_statistical_risk(path):
    a = np.load(path)
    return StatisticalRisk(
        a["dates"], pd.Index(a["names"]), a["loadings"], a["diagonal"]
    )


def portfolio_variance(weights, loadings, diagonal):
    weights = np.asarray(weights, float)
    return float(np.sum((weights @ loadings) ** 2) + np.sum(diagonal * weights**2))


def project_risk_line(
    target, minimum, passive, sleeve_fraction, loadings, diagonal, annual_target
):
    """Maximum retained QP target on one feasible line, not a QCQP optimum.

    Arrays cover candidate names followed by passive names. The chosen point
    stays within convex linear cash/capacity bounds. An unattainable volatility
    target selects the minimum-variance point on the line and is disclosed.
    """
    w = np.asarray(target, float)
    lower = np.asarray(minimum, float)
    p = np.asarray(passive, float)
    if (
        w.shape != lower.shape
        or len(p) < len(w)
        or not 0 < sleeve_fraction <= 1
        or annual_target <= 0
    ):
        raise ValueError("Invalid risk projection geometry")
    base = p.copy()
    base[: len(w)] += sleeve_fraction * lower
    delta = np.zeros_like(p)
    delta[: len(w)] = sleeve_fraction * (w - lower)
    limit = annual_target**2 / 252
    c = portfolio_variance(base, loadings, diagonal)
    a = portfolio_variance(delta, loadings, diagonal)
    b = 2 * float(
        (base @ loadings) @ (delta @ loadings) + np.sum(diagonal * base * delta)
    )
    before = c + b + a
    if before <= limit + 1e-14:
        mix = 1.0
        relaxed = False
    else:
        if a <= 1e-20:
            candidates = [0.0, 1.0]
            if abs(b) > 1e-20:
                candidates.append(float(np.clip((limit - c) / b, 0, 1)))
        else:
            disc = b * b - 4 * a * (c - limit)
            candidates = [0.0, 1.0, float(np.clip(-b / (2 * a), 0, 1))]
            if disc >= 0:
                candidates += [
                    float(np.clip((-b - np.sqrt(disc)) / (2 * a), 0, 1)),
                    float(np.clip((-b + np.sqrt(disc)) / (2 * a), 0, 1)),
                ]
        feasible = [v for v in candidates if c + b * v + a * v * v <= limit + 1e-12]
        relaxed = not feasible
        mix = (
            max(feasible)
            if feasible
            else min(candidates, key=lambda v: c + b * v + a * v * v)
        )
    result = lower + mix * (w - lower)
    after = c + b * mix + a * mix * mix
    return result, dict(
        risk_guard_lambda=mix,
        risk_guard_relaxed=relaxed,
        risk_guard_projected=mix < 1 - 1e-12,
        risk_sigma_before=float(np.sqrt(max(before, 0) * 252)),
        risk_sigma_after=float(np.sqrt(max(after, 0) * 252)),
        risk_vol_target=annual_target,
    )
