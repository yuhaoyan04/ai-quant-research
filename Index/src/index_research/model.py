"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

COLS = [f"x{i:02d}" for i in range(1, 19)]

HGB = dict(
    loss="squared_error",
    learning_rate=0.05,
    max_iter=100,
    max_leaf_nodes=15,
    min_samples_leaf=200,
    l2_regularization=10,
    max_bins=63,
    early_stopping=False,
    random_state=42,
)


def training_mask(frame, fit_date):
    known = frame.label_known.fillna("")
    year = int(fit_date[:4])
    return (
        frame.trade_date.ge(f"{year-4}-01-01")
        & frame.trade_date.lt(fit_date)
        & frame.feature_date.lt(frame.trade_date)
        & frame.is_train_anchor
        & frame.x_eligible
        & np.isfinite(frame.target)
        & known.ne("")
        & known.lt(fit_date)
    )


def date_weights(dates):
    s = pd.Series(np.asarray(dates), copy=False)
    counts = s.groupby(s, sort=False).transform("size")
    return (len(s) / (s.nunique() * counts)).to_numpy(dtype=float)


def centered_rank(values):
    s = pd.Series(np.asarray(values, dtype=float))
    if len(s) < 2 or s.nunique() <= 1:
        return np.zeros(len(s))
    ranks = (2 * (s.rank(method="average") - 1) / (len(s) - 1) - 1).to_numpy()
    return ranks - ranks.mean()


def center_scale(values, old):
    old = np.asarray(old, dtype=float)
    z = np.asarray(values, dtype=float)
    if not np.isfinite(z).all() or not np.isfinite(old).all():
        raise ValueError("Nonfinite score")
    oldsd = old.std(ddof=0)
    center = z - z.mean()
    sd = center.std(ddof=0)
    if oldsd == 0:
        return np.zeros(len(z)), False
    if sd == 0:
        return old - old.mean(), True
    return center * (oldsd / sd), False


def transform_predictions(prediction, eligible, old):
    prediction = np.asarray(prediction, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    old = np.asarray(old, dtype=float)
    if not np.isfinite(prediction[eligible]).all():
        raise ValueError("Nonfinite eligible model output")
    coverage = float(eligible.mean())
    all_fallback = coverage < 0.8
    raw = old.copy()
    if not all_fallback:
        raw[eligible] = centered_rank(prediction[eligible])
    score, degenerate = center_scale(raw, old)
    blend, blend_degenerate = center_scale(0.5 * score + 0.5 * old, old)
    return (
        score,
        blend,
        dict(
            coverage=coverage,
            date_fallback=all_fallback,
            rank_degenerate=degenerate,
            blend_degenerate=blend_degenerate,
        ),
    )


def fit_model(frame, fit_date):
    """Fixed HGB on mature, date-balanced samples from the previous four years."""
    sample = frame.loc[training_mask(frame, str(fit_date))]
    if sample.empty:
        raise ValueError("No mature training samples")
    x = sample[COLS].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Training features must be finite")
    model = HistGradientBoostingRegressor(**HGB)
    with threadpool_limits(limits=2):
        model.fit(
            x,
            sample.target.to_numpy(float),
            sample_weight=date_weights(sample.trade_date),
        )
    return model
