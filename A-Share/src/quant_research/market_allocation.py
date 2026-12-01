"""Bounded score tilts and train-only market exposure calibration."""

import numpy as np
from scipy.stats import rankdata


def score_tilt_weights(base, scores, mode, strength=0.5):
    base = np.asarray(base, dtype=float)
    s = np.asarray(scores, dtype=float)
    if (
        base.ndim != 1
        or base.shape != s.shape
        or not np.isfinite(base).all()
        or not np.isfinite(s).all()
        or (base < 0).any()
        or not 0 <= strength <= 1
    ):
        raise ValueError("Invalid long-only allocation inputs")
    n = len(base)
    total = base.sum()
    if not n or total == 0:
        return base.copy()
    if mode == "rank":
        z = (
            2 * (rankdata(s, method="average") - 1) / (n - 1) - 1
            if n > 1
            else np.zeros(1)
        )
    elif mode == "zscore":
        z = (
            np.tanh((s - s.mean()) / s.std(ddof=0))
            if s.std(ddof=0) > 0
            else np.zeros(n)
        )
    else:
        raise ValueError("Unknown prediction tilt")
    raw = base * (1 + strength * z)
    if not raw.any():
        raw = np.full(n, total / n)
    # Preserve missing-slot cash and the same 0.5/N .. 2/N risk-weight bounds.
    lo = 0.5 * total / n
    hi = 2 * total / n
    left, right = 0.0, 1.0
    while np.clip(raw * right, lo, hi).sum() < total:
        right *= 2
    for _ in range(70):
        mid = (left + right) / 2
        if np.clip(raw * mid, lo, hi).sum() < total:
            left = mid
        else:
            right = mid
    return np.clip(raw * ((left + right) / 2), lo, hi)


def quartile_exposure(predictions, calibration):
    p = np.asarray(predictions, dtype=float)
    c = np.asarray(calibration, dtype=float)
    if (
        c.ndim != 1
        or len(c) < 30
        or not np.isfinite(c).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Finite training calibration required")
    low, high = np.quantile(c, [0.25, 0.75])
    return 0.2 + 0.8 * np.clip((p - low) / max(high - low, 1e-8), 0, 1)


def causal_smoothing(values, initial, span=5):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or not 0 <= initial <= 1 or span < 1:
        raise ValueError("Invalid exposure path")
    alpha = 2 / (span + 1)
    last = initial
    out = []
    for value in values:
        if not 0 <= value <= 1:
            raise ValueError("Exposure must be long only")
        last = (1 - alpha) * last + alpha * value
        out.append(last)
    return np.array(out)
