import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge

from quant_research.close1d_baselines import ic_weights, native_penalized, spearman_columns, training_targets


def test_baseline_spearman_uses_average_ties_and_marks_constant_inputs():
    y = np.array([2., 4., 2., 1.])
    x = np.column_stack([y, -y, np.ones(len(y))])
    np.testing.assert_allclose(spearman_columns(x, y, minimum=4), [1., -1., np.nan])
    assert np.isnan(spearman_columns(x, y, minimum=5)).all()
    assert np.isnan(spearman_columns(x, np.zeros(len(y)), minimum=4)).all()


def test_ic_weight_is_signed_l1_normalized_equal_day_mean():
    days = np.array([[.5, -.4, np.nan], [np.nan, -.2, np.nan], [.1, -.3, np.nan]])
    weight, means, counts = ic_weights(days)
    np.testing.assert_allclose(means, [.3, -.3, 0.])
    np.testing.assert_array_equal(counts, [2, 3, 0])
    np.testing.assert_allclose(weight, [.5, -.5, 0.])
    np.testing.assert_array_equal(ic_weights(np.array([[np.nan, 0.]]))[0], [0., 0.])


def test_native_penalties_are_applied_in_original_factor_units():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 4)) * [100, .5, .03, 1.2]
    y = x @ np.array([.02, -.5, .3, 8.]) + 2
    weights = rng.uniform(.5, 1.5, len(y))
    estimators = {
        "ridge": Ridge(alpha=.01 * weights.sum()),
        "lasso": Lasso(alpha=.00002, tol=1e-12),
        "elasticnet": ElasticNet(alpha=.00004, l1_ratio=.5, tol=1e-12),
    }
    actual = native_penalized(x, y, weights, x, tuple(estimators), .01)
    for name, estimator in estimators.items():
        expected = estimator.fit(x, y, sample_weight=weights).predict(x)
        np.testing.assert_allclose(actual[name], expected, rtol=0, atol=1e-8)


def test_matured_training_targets_use_only_each_days_own_cross_section():
    values = np.array([2., 2., 5., -8., 8.])
    dates = np.array([0, 0, 0, 1, 1])
    np.testing.assert_allclose(training_targets(values, dates, "rank"), [-.5, -.5, 1., -1., 1.])
    np.testing.assert_allclose(training_targets(values, dates, "demeaned"), [0., 0., 3., -8., 8.])
    np.testing.assert_allclose(values, [2., 2., 5., -8., 8.])
