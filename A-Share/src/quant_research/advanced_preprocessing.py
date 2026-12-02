"""Contemporaneous input transforms and training-only return calibration."""

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression


def gaussian_from_rank(rankx):
    x = np.asarray(rankx, float)
    if x.ndim != 2 or not np.isfinite(x).all() or (abs(x) > 1 + 1e-12).any():
        raise ValueError("Finite daily RankX matrix required")
    n = len(x)
    if n <= 1:
        return np.zeros_like(x)
    ranks = 1 + (x + 1) * (n - 1) / 2
    return ndtri((ranks - 0.375) / (n + 0.25))


def conditional_rank(rankx, controls):
    x = np.asarray(rankx, float)
    if x.ndim != 2 or not np.isfinite(x).all() or len(set(controls)) != 2:
        raise ValueError("Two distinct contemporaneous control columns required")
    design = np.c_[np.ones(len(x)), x[:, controls]]
    beta = np.linalg.lstsq(design, x, rcond=1e-10)[0]
    residual = x - design @ beta
    residual[:, residual.std(axis=0) < 1e-10] = 0
    out = (
        np.zeros_like(x)
        if len(x) <= 1
        else 2 * (rankdata(residual, axis=0, method="average") - 1) / (len(x) - 1) - 1
    )
    out[:, controls] = x[:, controls]
    return out


def fit_whitening(x, dates, known, cutoff, shrinkage=0.2):
    x = np.asarray(x, float)
    dates = np.asarray(dates, dtype="datetime64[D]")
    known = np.asarray(known, dtype="datetime64[D]")
    mask = (
        (dates < np.datetime64(cutoff))
        & (known < np.datetime64(cutoff))
        & ~np.isnat(known)
    )
    if not mask.any() or x.ndim != 2 or len(x) != len(dates) or not 0 < shrinkage <= 1:
        raise ValueError("Whitening needs matured training rows")
    a = x[mask]
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite training factors")
    _, inv, count = np.unique(dates[mask], return_inverse=True, return_counts=True)
    w = 1 / (len(count) * count[inv])
    mean = w @ a
    centered = a - mean
    cov = (centered * w[:, None]).T @ centered
    diagonal = np.maximum(np.diag(cov), 1e-6)
    cov = (1 - shrinkage) * cov + shrinkage * np.diag(diagonal)
    # Row vectors multiply L^{-T}; test rows never influence L or the mean.
    transform = np.linalg.solve(np.linalg.cholesky(cov).T, np.eye(x.shape[1]))
    return mean, transform


def fit_return_calibration(
    raw,
    score_percentile,
    target,
    dates,
    known,
    cutoff,
    *,
    bins=20,
    prior_days=252,
    bounds=(0.25, 4.0)
):
    raw, q, y = [np.asarray(v, float) for v in [raw, score_percentile, target]]
    dates, known = [np.asarray(v, dtype="datetime64[D]") for v in [dates, known]]
    if raw.ndim != 1 or not all(v.shape == raw.shape for v in [q, y, dates, known]):
        raise ValueError("Calibration rows must align")
    mask = (
        (dates < np.datetime64(cutoff))
        & (known < np.datetime64(cutoff))
        & ~np.isnat(known)
        & np.isfinite(y)
    )
    if (
        not mask.any()
        or not np.isfinite(raw[mask]).all()
        or not np.isfinite(q[mask]).all()
    ):
        raise ValueError("No finite matured calibration population")
    raw, q, y, day = raw[mask], q[mask], y[mask], dates[mask]
    unique, inv, count = np.unique(day, return_inverse=True, return_counts=True)
    rawmean = np.bincount(inv, weights=raw) / count
    ymean = np.bincount(inv, weights=y) / count
    u = raw - rawmean[inv]
    v = y - ymean[inv]
    weights = 1 / (len(unique) * count[inv])
    den = float(weights @ (u * u))
    slope = 1.0 if den < 1e-20 else float(np.clip((weights @ (u * v)) / den, *bounds))
    bucket = np.clip((q * bins).astype(int), 0, bins - 1)
    cell = inv * bins + bucket
    shape = (len(unique), bins)
    n = np.bincount(cell, minlength=len(unique) * bins).reshape(shape)
    total = np.bincount(cell, weights=v, minlength=len(unique) * bins).reshape(shape)
    linear = np.bincount(cell, weights=slope * u, minlength=len(unique) * bins).reshape(
        shape
    )
    present = n > 0
    sums = np.divide(total, n, out=np.zeros_like(total), where=present).sum(axis=0)
    priors = np.divide(linear, n, out=np.zeros_like(linear), where=present).sum(axis=0)
    days = present.sum(axis=0)
    valid = days > 0
    if not valid.all():
        raise ValueError("Calibration bins lack mature support")
    empirical = sums / days
    prior = priors / days
    shrunk = (days * empirical + prior_days * prior) / (days + prior_days)
    mid = (np.arange(bins) + 0.5) / bins
    curve = IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(
        mid, shrunk, sample_weight=days
    )
    return dict(
        slope=slope,
        midpoints=mid.tolist(),
        curve=curve.tolist(),
        empirical=empirical.tolist(),
        linear_prior=prior.tolist(),
        bin_days=days.astype(int).tolist(),
        days=len(unique),
        rows=int(mask.sum()),
        last_label_known=str(known[mask].max()),
        cutoff=str(np.datetime64(cutoff)),
    )


def apply_return_calibration(raw, score_percentile, calibration, mode):
    raw, q = np.asarray(raw, float), np.asarray(score_percentile, float)
    if raw.shape != q.shape or not np.isfinite(raw).all() or not np.isfinite(q).all():
        raise ValueError("Finite current cross-section required")
    if mode == "scale":
        out = calibration["slope"] * (raw - raw.mean())
    elif mode == "curve":
        out = np.interp(q, calibration["midpoints"], calibration["curve"])
        out -= out.mean()
    else:
        raise ValueError("Unknown return calibration mode")
    return out
