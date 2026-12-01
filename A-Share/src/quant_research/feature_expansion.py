"""Causal, scale-invariant OHLC/amount candidates; no financial vintage assumptions."""

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

FAMILIES = {
    "structure": ["high_gap", "low_gap", "channel_position", "path_efficiency"],
    "distribution": ["skew", "excess_kurtosis", "lower_tail_mean", "return_q10"],
    "price_amount": [
        "return_amount_corr",
        "return_amount_change_corr",
        "signed_amount_balance",
        "amount_close_location",
    ],
    "bar_shape": [
        "body_share",
        "wick_imbalance",
        "gap_intraday_corr",
        "return_autocorr",
    ],
}
NAMES = [
    f"{base}_{n}d" for bases in FAMILIES.values() for base in bases for n in (20, 60)
]


def inputs(frame):
    # Subtract a *constant* scale for numerical stability. Every output is invariant
    # to that constant; a later anchor cannot change any historical output.
    scale = np.exp(frame.qfq_log_scale.to_numpy() - frame.qfq_log_scale.iloc[0])
    o, h, l, c = [
        frame[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")
    ]
    p = frame.pre_close.to_numpy(dtype=float)
    a = frame.amount.to_numpy(dtype=float)
    r = c / p - 1
    # A segment's first return is not allowed to bridge the preceding segment.
    r[0] = np.nan
    span = h - l
    div = lambda x: np.divide(x, span, out=np.zeros(len(c)), where=span > 0)
    return dict(
        c=c * scale,
        h=h * scale,
        l=l * scale,
        r=r,
        lr=np.log1p(r),
        a=a,
        la=np.log(np.where(a > 0, a, np.nan)),
        clv=div(2 * c - h - l),
        body=div(c - o),
        wick=div(h - np.maximum(o, c) - (np.minimum(o, c) - l)),
        gap=o / p - 1,
        intra=c / o - 1,
    )


def calculate_segment(frame):
    """One security and one uninterrupted QFQ segment, sorted by session."""
    d = {k: pd.Series(v, dtype=float) for k, v in inputs(frame).items()}
    out = {}
    for n in (20, 60):
        roll = lambda x: x.rolling(n, min_periods=n)
        corr = lambda a, b: roll(a).corr(b).clip(-1, 1)
        hi, lo = roll(d["h"]).max(), roll(d["l"]).min()
        var = roll(d["r"]).var(ddof=0)
        # Pandas skew/kurt are unbiased estimates; convert to population moments.
        out[f"high_gap_{n}d"] = d["c"] / hi - 1
        out[f"low_gap_{n}d"] = d["c"] / lo - 1
        out[f"channel_position_{n}d"] = (d["c"] - lo) / (hi - lo).where(hi > lo)
        path = roll(d["lr"].abs()).sum()
        out[f"path_efficiency_{n}d"] = (
            np.log(d["c"]).diff(n).abs() / path.where(path > 0)
        ).clip(0, 1)
        out[f"skew_{n}d"] = (
            roll(d["r"]).skew() * (n - 2) / np.sqrt(n * (n - 1))
        ).where(var > 1e-16)
        out[f"excess_kurtosis_{n}d"] = (
            (roll(d["r"]).kurt() * (n - 2) * (n - 3) / (n - 1) - 6) / (n + 1)
        ).where(var > 1e-16)
        k = int(np.ceil(0.2 * n))
        out[f"lower_tail_mean_{n}d"] = roll(d["r"]).apply(
            lambda x: np.partition(x, k - 1)[:k].mean(), raw=True
        )
        out[f"return_q10_{n}d"] = roll(d["r"]).quantile(0.1, interpolation="linear")
        out[f"return_amount_corr_{n}d"] = corr(d["r"], d["la"])
        out[f"return_amount_change_corr_{n}d"] = corr(d["r"], d["la"].diff())
        total = roll(d["a"]).sum()
        out[f"signed_amount_balance_{n}d"] = roll(
            np.sign(d["r"]) * d["a"]
        ).sum() / total.where(total > 0)
        out[f"amount_close_location_{n}d"] = roll(
            d["clv"] * d["a"]
        ).sum() / total.where(total > 0)
        out[f"body_share_{n}d"] = roll(d["body"]).mean()
        out[f"wick_imbalance_{n}d"] = roll(d["wick"]).mean()
        out[f"gap_intraday_corr_{n}d"] = corr(d["gap"], d["intra"])
        out[f"return_autocorr_{n}d"] = corr(d["r"], d["r"].shift())
    result = pd.DataFrame(out)[NAMES]
    return result.replace([np.inf, -np.inf], np.nan)


def reference_segment(frame):
    """Independent NumPy windows/moments, used for formula acceptance."""
    d = inputs(frame)
    out = np.full((len(frame), len(NAMES)), np.nan)

    def corr(a, b):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            return np.nan
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt(a @ a * (b @ b))
        return (a @ b) / den if den > 1e-12 else np.nan

    for t in range(len(frame)):
        for n in (20, 60):
            if t + 1 < n:
                continue
            w = {k: v[t - n + 1 : t + 1] for k, v in d.items()}
            hi, lo = np.max(w["h"]), np.min(w["l"])
            r = w["r"]
            z = r - r.mean()
            var = np.mean(z * z)
            total = w["a"].sum()
            values = {
                "high_gap": d["c"][t] / hi - 1,
                "low_gap": d["c"][t] / lo - 1,
                "channel_position": (d["c"][t] - lo) / (hi - lo) if hi > lo else np.nan,
                "path_efficiency": (
                    abs(np.log(d["c"][t] / d["c"][t - n])) / np.abs(w["lr"]).sum()
                    if t >= n and np.abs(w["lr"]).sum() > 0
                    else np.nan
                ),
                "skew": np.mean(z**3) / var**1.5 if var > 1e-16 else np.nan,
                "excess_kurtosis": (
                    np.mean(z**4) / var**2 - 3 if var > 1e-16 else np.nan
                ),
                "lower_tail_mean": (
                    np.sort(r)[: int(np.ceil(0.2 * n))].mean()
                    if np.isfinite(r).all()
                    else np.nan
                ),
                "return_q10": np.quantile(r, 0.1) if np.isfinite(r).all() else np.nan,
                "return_amount_corr": corr(r, w["la"]),
                "return_amount_change_corr": corr(
                    r, np.diff(d["la"], prepend=np.nan)[t - n + 1 : t + 1]
                ),
                "signed_amount_balance": (
                    np.sum(np.sign(r) * w["a"]) / total if total > 0 else np.nan
                ),
                "amount_close_location": (
                    np.sum(w["clv"] * w["a"]) / total if total > 0 else np.nan
                ),
                "body_share": w["body"].mean(),
                "wick_imbalance": w["wick"].mean(),
                "gap_intraday_corr": corr(w["gap"], w["intra"]),
                "return_autocorr": corr(
                    r, np.r_[np.nan, d["r"][:-1]][t - n + 1 : t + 1]
                ),
            }
            for base, value in values.items():
                out[t, NAMES.index(f"{base}_{n}d")] = value
    return pd.DataFrame(out, columns=NAMES)


def cross_section(x, method):
    """Fill contemporaneously; never fit a transform to future dates or labels."""
    x = np.asarray(x, dtype=float).copy()
    finite = np.isfinite(x)
    for j in range(x.shape[1]):
        median = np.median(x[finite[:, j], j]) if finite[:, j].any() else 0.0
        x[np.isnan(x[:, j]), j] = median
    if method == "rankx":
        return (
            2 * (rankdata(x, axis=0) - 1) / max(1, len(x) - 1) - 1
            if len(x) > 1
            else np.zeros_like(x)
        )
    if method == "gaussian":
        return ndtri((rankdata(x, axis=0) - 0.5) / len(x))
    if not np.isfinite(x).all():
        raise ValueError(
            "z transforms require an explicit infinity policy; raw infinities must not be silently replaced"
        )
    if method == "madz":
        center = np.median(x, axis=0)
        scale = 1.4826 * np.median(abs(x - center), axis=0)
        clip = 5
    elif method == "zscore":
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        clip = 3
    else:
        raise ValueError(method)
    return np.clip(
        np.divide(x - center, scale, out=np.zeros_like(x), where=scale > 1e-12),
        -clip,
        clip,
    )
