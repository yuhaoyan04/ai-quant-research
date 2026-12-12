"""Causal training population and ex-ante impact proxy; no future-volume input."""
import hashlib
import numpy as np

VARIANTS = ["liquid_rmse", "liquid_huber", "liquid_cost"]


def eligible(adv, sigma):
    a, s = np.asarray(adv, float), np.asarray(sigma, float)
    if a.shape != s.shape or a.ndim != 1: raise ValueError("Invalid known-liquidity vectors")
    return np.isfinite(a) & (a >= 5e7) & np.isfinite(s) & (s > 0)


def impact_proxy(adv, sigma):
    a, s = np.asarray(adv, float), np.asarray(sigma, float)
    out = np.full(a.shape, np.nan); ok = eligible(a, s)
    # Two legs, coefficient .5 each, representative child notional CNY500,000.
    out[ok] = np.clip(s[ok], .005, .15) * np.sqrt(5e5 / a[ok])
    return out


def centered_cost(adv, sigma, slices):
    cost = impact_proxy(adv, sigma)
    for s in slices:
        values = cost[s]; ok = np.isfinite(values)
        if ok.any(): values[ok] -= np.median(values[ok])
    return cost


def training_mask(dates, known, y, liquid, cut):
    d, k, y, l = np.asarray(dates), np.asarray(known), np.asarray(y), np.asarray(liquid, bool)
    if not (d.shape == k.shape == y.shape == l.shape) or d.ndim != 1: raise ValueError("Misaligned training arrays")
    if not "2020-01-01" <= cut <= "2024-01-01": raise ValueError("Unregistered/held-out cut")
    return (d >= np.datetime64("2010-01-01")) & (d < np.datetime64(cut)) & ~np.isnat(k) & (k < np.datetime64(cut)) & np.isfinite(y) & l


def target(base_median, cost, variant):
    if variant not in VARIANTS: raise ValueError("Unknown training recipe")
    y = np.asarray(base_median, float)
    return y - np.asarray(cost, float) if variant == "liquid_cost" else y.copy()


def parameters(variant):
    if variant not in VARIANTS: raise ValueError("Unknown training recipe")
    return dict(iterations=240, depth=6, learning_rate=.04, l2_leaf_reg=100,
        loss_function="Huber:delta=0.05" if variant=="liquid_huber" else "RMSE",
        bootstrap_type="Bernoulli", subsample=.75, random_seed=42, thread_count=4,
        verbose=False, allow_writing_files=False)


def array_digest(x):
    a = np.ascontiguousarray(x)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode()); h.update(a.view("u1"))
    return h.hexdigest()
