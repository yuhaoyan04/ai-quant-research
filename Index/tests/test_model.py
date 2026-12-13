import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from index_research.model import (
    training_mask,
    date_weights,
    centered_rank,
    transform_predictions,
    center_scale,
)


def cohort():
    return pd.DataFrame(
        dict(
            trade_date=[
                "2016-01-04",
                "2019-12-20",
                "2019-12-23",
                "2019-12-24",
                "2019-12-25",
                "2019-12-26",
                "2019-12-27",
                "2015-12-28",
            ],
            feature_date=[
                "2015-12-31",
                "2019-12-19",
                "2019-12-20",
                "2019-12-23",
                "2019-12-24",
                "2019-12-25",
                "2019-12-26",
                "2015-12-25",
            ],
            is_train_anchor=[True] * 6 + [False, True],
            x_eligible=[True] * 4 + [False, True, True, True],
            target=[0.01, 0.02, 0.03, np.nan, 0.04, 0.05, 0.06, 0.07],
            label_known=[
                "2016-01-13",
                "2019-12-31",
                "2020-01-01",
                None,
                "2019-12-31",
                None,
                "2019-12-31",
                "2016-01-06",
            ],
        )
    )


def test_purge_strict_label_boundary_unknown_y_and_four_year_window():
    q = cohort()
    before = q.target.copy()
    mask = training_mask(q, "2020-01-01")
    assert mask.tolist() == [True, True, False, False, False, False, False, False]
    pd.testing.assert_series_equal(before, q.target)
    q.loc[0, "feature_date"] = q.loc[0, "trade_date"]
    assert not training_mask(q, "2020-01-01").iloc[0]


def test_future_label_perturbation_and_append_do_not_change_training():
    q = cohort()
    old = q.loc[training_mask(q, "2020-01-01")].copy()
    q.loc[q.label_known.fillna("9999").ge("2020-01-01"), "target"] = 1e12
    future = pd.DataFrame(
        dict(
            trade_date=["2021-01-04"],
            feature_date=["2020-12-31"],
            is_train_anchor=[True],
            x_eligible=[True],
            target=[-1e12],
            label_known=["2021-01-13"],
        )
    )
    q = pd.concat([q, future], ignore_index=True)
    pd.testing.assert_frame_equal(q.loc[training_mask(q, "2020-01-01")], old)


def test_equal_date_weights_mean_one_despite_unequal_cross_sections():
    dates = np.array(["a"] * 2 + ["b"] * 7 + ["c"] * 3)
    w = date_weights(dates)
    np.testing.assert_allclose(w.mean(), 1, rtol=1e-15)
    np.testing.assert_allclose(
        [w[dates == d].sum() for d in ["a", "b", "c"]], len(dates) / 3, rtol=1e-15
    )


def test_ridge_penalty_matches_weighted_mse_plus_point001_norm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 4))
    y = rng.normal(size=12)
    w = date_weights(["a"] * 2 + ["b"] * 7 + ["c"] * 3)
    xm = np.average(x, axis=0, weights=w)
    ym = np.average(y, weights=w)
    xc = x - xm
    yc = y - ym
    expected = np.linalg.solve(
        (xc.T * w) @ xc / len(x) + 0.001 * np.eye(4), (xc.T * w) @ yc / len(x)
    )
    model = Ridge(alpha=len(x) * 0.001, fit_intercept=True, solver="cholesky").fit(
        x, y, sample_weight=w
    )
    np.testing.assert_allclose(model.coef_, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        model.intercept_, ym - xm @ expected, rtol=1e-12, atol=1e-14
    )


def test_coverage_threshold_and_member_fallback_before_full_book_scale():
    old = np.array([0.8, -0.1, 0.1, -0.4, 0.2])
    eligible = np.array([True, True, True, True, False])
    pred = np.array([3.0, 1.0, 2.0, 4.0, np.nan])
    score, blend, meta = transform_predictions(pred, eligible, old)
    assert meta["coverage"] == 0.8 and not meta["date_fallback"]
    raw = old.copy()
    raw[eligible] = np.array([1 / 3, -1, -1 / 3, 1])
    expected, _ = center_scale(raw, old)
    np.testing.assert_allclose(score, expected, rtol=1e-14, atol=1e-15)
    eligible[3] = False
    score, blend, meta = transform_predictions(pred, eligible, old)
    assert meta["date_fallback"]
    np.testing.assert_allclose(score, old - old.mean(), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(blend, old - old.mean(), rtol=1e-14, atol=1e-15)


def test_rank_ties_constant_output_and_explicit_nonfinite_failure():
    np.testing.assert_array_equal(centered_rank([1, 1, 1]), [0, 0, 0])
    np.testing.assert_allclose(centered_rank([1, 1, 2]), [-0.5, -0.5, 1])
    old = np.array([-0.3, 0.1, 0.2])
    s, b, m = transform_predictions([7, 7, 7], [True] * 3, old)
    assert m["rank_degenerate"]
    np.testing.assert_allclose(s, old - old.mean())
    with pytest.raises(ValueError):
        transform_predictions([1, np.nan, 3], [True] * 3, old)
    s, b, m = transform_predictions([np.nan, np.nan, np.nan], [False] * 3, old)
    assert m["date_fallback"]
    assert np.isfinite(s).all()


def test_full_book_and_blended_scores_have_legacy_population_scale():
    rng = np.random.default_rng(7)
    old = rng.normal(0.03, 0.3, 1000)
    pred = rng.normal(size=1000)
    eligible = np.ones(1000, dtype=bool)
    eligible[:111] = False
    pred[~eligible] = np.nan
    s, b, m = transform_predictions(pred, eligible, old)
    for z in [s, b]:
        np.testing.assert_allclose(z.mean(), 0, atol=1e-15)
        np.testing.assert_allclose(z.std(ddof=0), old.std(ddof=0), rtol=1e-14)
    s, b, m = transform_predictions(pred, eligible, np.ones(1000))
    np.testing.assert_array_equal(s, np.zeros(1000))
    np.testing.assert_array_equal(b, np.zeros(1000))
