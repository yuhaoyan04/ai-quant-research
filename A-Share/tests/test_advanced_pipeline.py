"""Causal transforms, positive risk geometry and feasible risk-budget controls."""

from datetime import date
import numpy as np
import pandas as pd
import pytest

from quant_research.advanced_preprocessing import (
    gaussian_from_rank,
    conditional_rank,
    fit_whitening,
    fit_return_calibration,
    apply_return_calibration,
)
from quant_research.statistical_risk import (
    pca_snapshot,
    StatisticalRisk,
    portfolio_variance,
    project_risk_line,
)


def test_gaussian_rank_symmetry_ties_and_singleton():
    x = np.array([[-1, -0.5], [0, -0.5], [1, 1.0]])
    g = gaussian_from_rank(x)
    assert np.isfinite(g).all() and g[0, 0] == pytest.approx(-g[2, 0])
    assert g[0, 1] == g[1, 1]
    np.testing.assert_array_equal(gaussian_from_rank([[0, 0]]), [[0, 0]])


def test_conditional_features_remove_affine_control_and_preserve_controls():
    a = np.linspace(-1, 1, 20)
    b = a * a - 0.4
    x = np.c_[a, b, 0.2 + 3 * a - 2 * b, np.sin(a * 5)]
    result = conditional_rank(x, [0, 1])
    np.testing.assert_array_equal(result[:, :2], x[:, :2])
    np.testing.assert_allclose(result[:, 2], 0, atol=1e-12)
    assert result[:, 3].std() > 0.1


def test_training_whitening_cannot_see_future_values_or_boundary_labels():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 4))
    days = pd.date_range("2019-01-01", periods=40).to_numpy()
    known = days + np.timedelta64(7, "D")
    cut = "2019-02-01"
    mean, transform = fit_whitening(x, days, known, cut)
    mutable = x.copy()
    mutable[known >= np.datetime64(cut)] = 1e20
    a, b = fit_whitening(mutable, days, known, cut)
    np.testing.assert_array_equal(mean, a)
    np.testing.assert_array_equal(transform, b)
    assert np.linalg.eigvalsh(transform @ transform.T).min() > 0


def calibration_example():
    rng = np.random.default_rng(7)
    n = 100
    dates = np.repeat(
        np.array(["2018-01-02", "2018-01-03", "2018-01-04"], dtype="datetime64[D]"), n
    )
    q = np.tile((np.arange(n) + 0.5) / n, 3)
    raw = 0.01 * (q - 0.5)
    y = 1.8 * raw + rng.normal(0, 0.001, len(raw))
    known = dates + np.timedelta64(7, "D")
    return raw, q, y, dates, known


def test_return_curve_is_monotone_return_valued_and_train_only():
    raw, q, y, days, known = calibration_example()
    c = fit_return_calibration(raw, q, y, days, known, "2019-01-01", bins=10)
    assert 0.25 <= c["slope"] <= 4 and (np.diff(c["curve"]) >= -1e-15).all()
    future = dict(
        raw=np.r_[raw, 1e12],
        score_percentile=np.r_[q, 0.999],
        target=np.r_[y, -1e12],
        dates=np.r_[days, np.datetime64("2020-01-02")],
        known=np.r_[known, np.datetime64("2020-01-13")],
    )
    other = fit_return_calibration(**future, cutoff="2019-01-01", bins=10)
    assert c == other
    out = apply_return_calibration(raw[:100], q[:100], c, "curve")
    assert abs(out.mean()) < 1e-15 and abs(out).max() < 0.1
    scale = apply_return_calibration(raw[:100], q[:100], c, "scale")
    np.testing.assert_allclose(scale, c["slope"] * (raw[:100] - raw[:100].mean()))


def test_statistical_risk_psd_and_unknown_stock_fallback():
    rng = np.random.default_rng(9)
    returns = rng.normal(size=(120, 12)) * 0.02
    returns[:50, 0] = np.nan
    load, diagonal, valid = pca_snapshot(returns)
    assert not valid[0]
    cov = load @ load.T + np.diag(diagonal)
    assert np.linalg.eigvalsh(cov).min() > 0
    risk = StatisticalRisk(
        np.array(["2019-12-31"], dtype="datetime64[D]"),
        pd.Index([str(i) for i in range(12)]),
        load[None],
        diagonal[None],
    )
    b, d, when = risk.at(date(2020, 1, 2), ["1", "new"])
    np.testing.assert_array_equal(b[1], np.zeros(5))
    assert d[1] == 0.0009
    with pytest.raises(ValueError, match="matured"):
        risk.at(date(2019, 1, 1), ["1"])


def test_risk_projection_preserves_cash_capacity_and_hits_feasible_budget():
    target = np.array([0.8, 0.2])
    minimum = np.array([0.1, 0])
    p = np.zeros(2)
    b = np.array([[0.03], [0.01]])
    d = np.full(2, 0.0001)
    result, audit = project_risk_line(target, minimum, p, 0.2, b, d, 0.05)
    assert (result >= minimum - 1e-12).all() and (result <= target + 1e-12).all()
    assert result.sum() <= target.sum() + 1e-12
    assert audit["risk_sigma_after"] <= 0.05 + 1e-8 and not audit["risk_guard_relaxed"]
    assert portfolio_variance(0.2 * result, b, d) * 252 <= 0.05**2 + 1e-10


def test_unavoidable_passive_risk_is_disclosed_not_falsely_eliminated():
    target = np.array([0.2])
    minimum = np.array([0.1])
    p = np.array([0.0, 0.8])
    b = np.array([[0.01], [0.05]])
    d = np.full(2, 0.0001)
    result, audit = project_risk_line(target, minimum, p, 0.2, b, d, 0.02)
    assert audit["risk_guard_relaxed"] and audit["risk_sigma_after"] > 0.02
    assert minimum[0] - 1e-12 <= result[0] <= target[0] + 1e-12


def test_advanced_design_preserves_all_138_cases_and_unique_configuration_keys():
    from pathlib import Path
    import sys
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from research_advanced_pipeline_v37 import CONFIG, design

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        result = {}
        for key, value in node.value:
            name = loader.construct_object(key, deep=deep)
            if name in result:
                raise ValueError(f"duplicate setting: {name}")
            result[name] = loader.construct_object(value, deep=deep)
        return result

    UniqueLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping
    )
    config = yaml.load(CONFIG.read_text(), Loader=UniqueLoader)
    assert isinstance(config["output"], str) and isinstance(
        config["output_calibration"], dict
    )
    assert len(design(False)[2]) * 5 + len(design(True)[2]) == 138
