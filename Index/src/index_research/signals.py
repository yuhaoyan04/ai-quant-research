"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd


def centered_rank(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Eligible prediction is nonfinite")
    if len(x) < 2 or np.unique(x).size <= 1:
        return np.zeros(len(x))
    z = 2 * (pd.Series(x).rank(method="average").to_numpy() - 1) / (len(x) - 1) - 1
    return z - z.mean()


def full_scale(x, old):
    x = np.asarray(x, dtype=float)
    old = np.asarray(old, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(old).all():
        raise ValueError("Nonfinite full-book score")
    oldsd = old.std(ddof=0)
    z = x - x.mean()
    sd = z.std(ddof=0)
    if oldsd == 0:
        return np.zeros(len(x)), False
    if sd == 0:
        return old - old.mean(), True
    return z * (oldsd / sd), False


def cardinal_map(prediction):
    prediction = np.asarray(prediction, dtype=float)
    rank = centered_rank(prediction)
    if len(prediction) == 0:
        return prediction.copy(), rank
    z = prediction - prediction.mean()
    sd = z.std(ddof=0)
    if sd == 0 or np.unique(prediction).size <= 1:
        return np.zeros(len(z)), rank
    return z * (rank.std(ddof=0) / sd), rank


def cardinal_book(prediction, eligible, old):
    prediction = np.asarray(prediction, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    old = np.asarray(old, dtype=float)
    mapped, rank = cardinal_map(prediction[eligible])
    pre = old.copy()
    coverage = float(eligible.mean())
    if coverage >= 0.8:
        pre[eligible] = mapped
    result, degenerate = full_scale(pre, old)
    return result, dict(
        eligible_mapped=mapped,
        eligible_rank=rank,
        pre_full_book=pre,
        date_fallback=coverage < 0.8,
        degenerate=degenerate,
    )


def rank_book(prediction, eligible, old):
    eligible = np.asarray(eligible, dtype=bool)
    pre = np.asarray(old, dtype=float).copy()
    if eligible.mean() >= 0.8:
        pre[eligible] = centered_rank(np.asarray(prediction)[eligible])
    return full_scale(pre, old)[0]


def cubic_book(source, old):
    return full_scale(np.asarray(source, dtype=float) ** 3, old)


def correlation(x, y, rank=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return np.nan
    if rank:
        x = pd.Series(x).rank().to_numpy()
        y = pd.Series(y).rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def score_components(prediction, eligible, prior):
    """The two fixed heads and their mean; no label, return or parameter search."""
    prior = np.asarray(prior, float)
    cardinal, _ = cardinal_book(prediction, eligible, prior)
    ranked = rank_book(prediction, eligible, prior)
    blended = full_scale(0.5 * ranked + 0.5 * prior, prior)[0]
    cubic = cubic_book(blended, prior)[0]
    a = 0.0025 * cardinal
    b = 0.0025 * cubic
    return {"alpha_hgb_cardinal": a, "alpha_hgb_blend_cubic": b, "alpha": 0.5 * (a + b)}


def ranked(series):
    ranks = series.rank(pct=True)
    return (2 * (ranks - ranks.mean())).fillna(0).to_numpy(dtype=float)


def features(close, segment, returns, amount):
    """All observations are at the signal close; caller selects strictly prior session.

    Segment equality and complete rolling windows prevent comparison across broken
    adjustment chains. NaNs do not create zero returns or fabricated liquidity.
    """
    same = segment.eq(segment.shift(120))
    momentum = (close.shift(20) / close.shift(120) - 1).where(same)
    reversal = -(close / close.shift(5) - 1).where(segment.eq(segment.shift(5)))
    vol = returns.rolling(60, min_periods=60).std().where(segment.eq(segment.shift(60)))
    adv = amount.rolling(20, min_periods=20).mean()
    return {
        "momentum": momentum,
        "reversal": reversal,
        "lowvol": -vol,
        "volatility": vol,
        "adv": adv,
    }


def score_vectors(raw):
    scores = {key: ranked(raw[key]) for key in ("momentum", "reversal", "lowvol")}
    scores["blend"] = np.mean(list(scores.values()), axis=0)
    return scores
