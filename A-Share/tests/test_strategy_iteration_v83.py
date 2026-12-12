import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from quant_research.strategy_iteration_v83 import variants, blend, robust_z, symmetric, admission


def test_control_matches_original_and_permutation():
    rng = np.random.default_rng(83)
    x = rng.normal(size=80); q, v, b = rng.normal(size=(3, 80))
    s = variants()[0]
    actual = blend({"cat": x}, q, v, b, s)
    expected = .2 * (2 * (rankdata(x) - 1) / 79 - 1) + .25 * q - .25 * v - .3 * b
    np.testing.assert_array_equal(actual, expected)
    ix = rng.permutation(80)
    np.testing.assert_array_equal(blend({"cat": x[ix]}, q[ix], v[ix], b[ix], s), actual[ix])


def test_robust_scale_affine_invariant_constant_and_bad_data():
    x = np.array([-100, -2, -1, 0, 1, 2, 100.])
    np.testing.assert_allclose(robust_z(7*x+1000), robust_z(x), atol=1e-14)
    assert robust_z(x).min() == -1 and robust_z(x).max() == 1
    np.testing.assert_array_equal(robust_z(np.ones(10)), np.zeros(10))
    np.testing.assert_array_equal(symmetric(np.ones(10)), np.zeros(10))
    with pytest.raises(ValueError): robust_z([1, np.nan])


def test_ensemble_ranks_before_mixing_and_model_only():
    s = next(s for s in variants() if s["name"] == "ensemble_cat_ridge")
    x = {"cat": np.array([1., 4, 2]), "ridge": np.array([10., 0, 5])}
    s = dict(s, model_weight=1.)
    result = blend(x, np.zeros(3), np.zeros(3), np.zeros(3), s)
    expected = .7 * symmetric(x["cat"]) + .3 * symmetric(x["ridge"])
    np.testing.assert_array_equal(result, expected)
    s["model_mix"] = {"cat": -1., "ridge": 2.}
    with pytest.raises(ValueError): blend(x, np.zeros(3), np.zeros(3), np.zeros(3), s)


def test_gate_rejects_cash_improvement_missing_cuts_and_median_pitfall():
    b = pd.DataFrame(dict(cut=list(range(2020, 2025)), sharpe=[1., 1.1, 1.2, 1.3, 1.4],
                          max_drawdown=.2, cagr=.12, mean_gross=.96))
    a = b.copy(); a.sharpe += .03
    assert admission(a, b)["passed"]
    a.mean_gross = .94
    assert not admission(a, b)["passed"]
    with pytest.raises(ValueError): admission(a.iloc[:-1], b)
    a = b.copy(); a.sharpe += .001
    assert not admission(a, b)["checks"]["sharpe_median_gain"]
    b.sharpe = [0., 1, 2, 3, 4]
    a = b.copy(); a.sharpe = [.1, 1.1, 1.9, 3.1, 4.1]
    g = admission(a, b)
    assert g["checks"]["four_paired_wins"] and g["checks"]["paired_median_gain"]
    assert not g["checks"]["sharpe_median_gain"]
