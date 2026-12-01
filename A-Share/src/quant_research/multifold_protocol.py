"""Purged temporal folds and long-only prediction-to-weight rules."""

import numpy as np


def matured_mask(dates, known, y, cutoff):
    dates = np.asarray(dates, dtype="datetime64[D]")
    known = np.asarray(known, dtype="datetime64[D]")
    y = np.asarray(y, dtype=float)
    cutoff = np.datetime64(cutoff, "D")
    if dates.shape != known.shape or dates.shape != y.shape:
        raise ValueError("Unaligned training clocks")
    return np.isfinite(y) & ~np.isnat(known) & (dates < cutoff) & (known < cutoff)


def direct_weights(scores, mode):
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Finite stock predictions required")
    if not len(values):
        return values.copy()
    if mode == "positive":
        raw = np.maximum(values, 0)
    elif mode == "softmax":
        scale = values.std(ddof=0)
        z = (values - values.mean()) / scale if scale > 0 else np.zeros(len(values))
        z = np.clip(z, -5, 5)
        raw = np.exp(z - z.max())
    else:
        raise ValueError("Unknown direct weighting")
    return raw / raw.sum() if raw.sum() > 0 else np.full(len(values), 1 / len(values))


def training_ic_buckets(ic, absolute=False, groups=10):
    ic = np.asarray(ic, dtype=float)
    if ic.ndim != 1 or len(ic) < groups or not np.isfinite(ic).all():
        raise ValueError("Enough finite training ICs required")
    key = abs(ic) if absolute else ic
    order = np.argsort(key, kind="stable")
    out = np.empty(len(ic), dtype=int)
    out[order] = np.minimum(groups - 1, np.arange(len(ic)) * groups // len(ic))
    return out
