"""Convex return ensembles with a separate, dimensionless selection channel."""

import numpy as np
from scipy.stats import rankdata


def daily_rank(values, dates):
    values = np.asarray(values, float)
    dates = np.asarray(dates, dtype="datetime64[D]")
    if (
        values.ndim not in [1, 2]
        or len(values) != len(dates)
        or not np.isfinite(values).all()
        or np.isnat(dates).any()
    ):
        raise ValueError("Aligned finite predictions and signal dates required")
    if len(dates) and (dates[1:] < dates[:-1]).any():
        raise ValueError("Signal dates must be sorted")
    out = np.zeros_like(values)
    cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a > 1:
            out[a:b] = (
                2 * (rankdata(values[a:b], axis=0, method="average") - 1) / (b - a - 1)
                - 1
            )
    return out


def mix_predictions(predictions, weights, dates, ranking="raw"):
    matrix = np.asarray(predictions, float)
    weights = np.asarray(weights, float)
    if (
        matrix.ndim != 2
        or weights.shape != (matrix.shape[1],)
        or not np.isfinite(matrix).all()
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Aligned finite ensemble components required")
    if (weights < 0).any() or abs(weights.sum() - 1) > 1e-12:
        raise ValueError("Ensemble weights must be nonnegative and sum to one")
    if ranking not in {"raw", "rank"}:
        raise ValueError("Unknown selection transform")
    raw = matrix @ weights
    selection = raw if ranking == "raw" else daily_rank(matrix, dates) @ weights
    return raw, daily_rank(selection, dates)


def fit_oof_pair(
    a,
    b,
    target,
    dates,
    known,
    model_cutoffs,
    cutoff,
    *,
    shrinkage=0.1,
    prior=0.5,
    lower=0.1,
    upper=0.9
):
    """Two-model convex regression, date-equal, with training-only OOF labels.

    Models must have been trained no later than each signal and all consumed
    labels must be strictly mature before the outer cutoff. Outer-test values
    are ignored even when included in the supplied storage arrays.
    """
    a, b, target = [np.asarray(x, float) for x in [a, b, target]]
    dates, known, trained = [
        np.asarray(x, dtype="datetime64[D]") for x in [dates, known, model_cutoffs]
    ]
    if a.ndim != 1 or not all(
        x.shape == a.shape for x in [b, target, dates, known, trained]
    ):
        raise ValueError("OOF rows and clocks must align")
    if not 0 <= lower <= prior <= upper <= 1 or shrinkage < 0:
        raise ValueError("Invalid convex mixing prior/bounds")
    cut = np.datetime64(cutoff, "D")
    mask = (dates < cut) & (known < cut) & ~np.isnat(known) & np.isfinite(target)
    if (
        not mask.any()
        or np.isnat(dates[mask]).any()
        or np.isnat(trained[mask]).any()
        or (trained[mask] > dates[mask]).any()
    ):
        raise ValueError("OOF rows use future/resubstitution models or immature labels")
    if not np.isfinite(a[mask]).all() or not np.isfinite(b[mask]).all():
        raise ValueError("Nonfinite training OOF predictions")
    signal, inv, counts = np.unique(
        dates[mask], return_inverse=True, return_counts=True
    )
    sample_weight = 1 / (len(signal) * counts[inv])
    delta = a[mask] - b[mask]
    second = float(sample_weight @ (delta**2))
    cross = float(sample_weight @ (delta * (target[mask] - b[mask])))
    w = (
        prior
        if second <= 1e-20
        else float(
            np.clip(
                (cross + shrinkage * second * prior) / ((1 + shrinkage) * second),
                lower,
                upper,
            )
        )
    )
    error = w * a[mask] + (1 - w) * b[mask] - target[mask]
    return w, dict(
        rows=int(mask.sum()),
        days=len(signal),
        last_signal=str(dates[mask].max()),
        last_label_known=str(known[mask].max()),
        cutoff=str(cut),
        xgb_weight=w,
        difference_second_moment=second,
        oof_mse=float(sample_weight @ error**2),
        objective=float(
            sample_weight @ error**2 + shrinkage * second * (w - prior) ** 2
        ),
    )
