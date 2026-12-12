"""Synthetic falsification for the V78 equal-date weighted bootstrap."""
import numpy as np

from models_review_v79 import date_draw_counts


def test_weighted_bootstrap_gives_equal_probability_to_signal_dates():
    # One date has 98x the rows of either other date. Row sampling therefore
    # fails this test badly, while V78's inverse-date-count weights should pass.
    dates = np.array(["2024-01-02"] + ["2024-01-03"] + ["2024-01-04"] * 98,
                     dtype="datetime64[ns]")
    counts = np.bincount(np.unique(dates, return_inverse=True)[1])
    weights = len(dates) / (len(counts) * counts[np.unique(dates, return_inverse=True)[1]])
    draws = date_draw_counts(dates, weights, seed=42, n_draws=300_000)
    np.testing.assert_allclose(draws / draws.sum(), np.full(3, 1 / 3), atol=0.004)


def test_unweighted_row_sampling_is_detectably_not_equal_date():
    dates = np.array(["2024-01-02"] + ["2024-01-03"] + ["2024-01-04"] * 98,
                     dtype="datetime64[ns]")
    draws = date_draw_counts(dates, np.ones(len(dates)), seed=42, n_draws=30_000)
    assert draws[-1] / draws.sum() > 0.97
