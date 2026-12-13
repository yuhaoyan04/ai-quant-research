"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

INDUSTRIES = [*"ABCDEFGHIJKLMNOPQRS", "LEGACY_SOCIAL_SERVICES", "UNKNOWN"]


def fit_cross_section(returns, groups, values, valid_style, caps, non_st):
    observed = np.isfinite(returns)
    eligible = observed & np.isfinite(caps) & (caps > 0) & non_st
    if eligible.sum() < 100 or (valid_style[eligible].sum(axis=0) < 50).any():
        return None
    weight = np.sqrt(caps[eligible])
    weight /= weight.sum()
    k = len(INDUSTRIES)
    y, x, sector = returns[eligible], values[eligible], groups[eligible]
    mass = np.bincount(sector, weights=weight, minlength=k)
    denominator = np.where(mass > 0, mass, 1.0)
    average_y = np.bincount(sector, weights=y * weight, minlength=k) / denominator
    average_x = np.column_stack(
        [
            np.bincount(sector, weights=col * weight, minlength=k) / denominator
            for col in x.T
        ]
    )
    scale = np.sqrt(weight)
    style, _, rank, _ = np.linalg.lstsq(
        (x - average_x[sector]) * scale[:, None],
        (y - average_y[sector]) * scale,
        rcond=None,
    )
    if rank != values.shape[1]:
        return None
    intercepts = average_y - average_x @ style
    market = mass @ intercepts
    industry = np.where(mass > 0, intercepts - market, 0.0)
    implied = market + industry[groups] + values @ style
    residual = returns - implied
    baseline = weight @ np.square(y - weight @ y)
    r_squared = (
        1 - (weight @ np.square(residual[eligible])) / baseline
        if baseline > 0
        else np.nan
    )
    return np.r_[market, industry, style], residual, eligible, mass > 0, r_squared


def shrink_factor(history):
    x = np.asarray(history, float)
    if len(x) < 120 or not np.isfinite(x).all():
        raise ValueError("Insufficient finite factor history")
    scale = x.std(axis=0, ddof=1)
    nonzero = scale > 1e-12
    covariance = np.zeros((x.shape[1], x.shape[1]))
    model = LedoitWolf().fit(x[:, nonzero] / scale[nonzero])
    covariance[np.ix_(nonzero, nonzero)] = model.covariance_ * np.outer(
        scale[nonzero], scale[nonzero]
    )
    eigen, vector = np.linalg.eigh(covariance)
    if eigen.min() < -1e-12:
        raise ValueError("Non-PSD covariance")
    return (
        covariance,
        np.sqrt(eigen.clip(0))[:, None] * vector.T,
        float(model.shrinkage_),
    )


def specific_shrink(residual, groups, stale_age):
    n = np.isfinite(residual).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(residual, axis=0) / np.maximum(n, 1)
        variance = np.nansum((residual - mean) ** 2, axis=0) / np.maximum(n - 1, 1)
    usable = (n >= 60) & np.isfinite(variance) & (variance > 1e-10)
    if not usable.any():
        raise ValueError("No usable specific history")
    prior = np.full(len(n), np.median(variance[usable]))
    for group in np.unique(groups):
        peer = usable & (groups == group)
        if peer.sum() >= 5:
            prior[groups == group] = np.median(variance[peer])
    weight = np.where(usable, n / (n + 60.0), 0.0)
    d = weight * variance + (1 - weight) * prior
    uncertain = (~usable) | (stale_age > 20)
    d[uncertain] = np.maximum(d[uncertain], prior[uncertain]) * 2
    return np.maximum(d, 1e-8), n, uncertain


def raw_beta(history, market):
    x = np.asarray(history, float)
    m = np.asarray(market, float)
    valid = np.isfinite(x) & np.isfinite(m[:, None])
    n = valid.sum(axis=0)
    y = np.where(valid, x, 0)
    z = np.where(valid, m[:, None], 0)
    sx = y.sum(axis=0)
    sm = z.sum(axis=0)
    cov = (y * z).sum(axis=0) - sx * sm / np.maximum(n, 1)
    var = (z * z).sum(axis=0) - sm**2 / np.maximum(n, 1)
    estimate = np.divide(cov, var, out=np.ones(len(n)), where=(n >= 60) & (var > 1e-12))
    weight = np.where(n >= 60, n / (n + 60.0), 0.0)
    return weight * estimate + (1 - weight), n


def price_beta_style(beta, history_n, exposure_age):
    beta = np.asarray(beta, float)
    history_n = np.asarray(history_n)
    exposure_age = np.asarray(exposure_age)
    valid = np.isfinite(beta) & (history_n >= 60) & (exposure_age == 0)
    if valid.sum() < 100:
        raise ValueError("Insufficient contemporaneous price-beta cross section")
    lo, hi = np.quantile(beta[valid], [0.01, 0.99])
    clipped = np.clip(beta, lo, hi)
    center = clipped[valid].mean()
    scale = clipped[valid].std()
    if not scale > 1e-12:
        raise ValueError("Price beta cross section has no dispersion")
    return (
        (clipped - center) / scale,
        ~valid,
        dict(
            winsor_low=float(lo),
            winsor_high=float(hi),
            mean=float(center),
            std=float(scale),
            eligible=int(valid.sum()),
        ),
    )


def identity_buffer(ids):
    return ids.to_numpy(dtype=object, copy=True)


STYLES = ["size", "momentum"]
NAMES = ["market", *[f"industry_{i}" for i in INDUSTRIES], *STYLES]
