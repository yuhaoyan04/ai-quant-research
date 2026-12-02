"""Ensemble units, future-label isolation and independent mixing objective."""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from quant_research.model_ensemble import daily_rank, fit_oof_pair, mix_predictions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_rank_selection_keeps_the_return_channel_in_return_units():
    dates = np.array(["2020-01-02"] * 4, dtype="datetime64[D]")
    matrix = np.array([[0.10, -0.001], [0.05, 0.009], [-0.02, 0.002], [0.01, -0.004]])
    raw, order = mix_predictions(matrix, [0.5, 0.5], dates, "rank")
    np.testing.assert_allclose(raw, matrix.mean(axis=1))
    np.testing.assert_allclose(
        order, daily_rank(daily_rank(matrix, dates).mean(axis=1), dates)
    )
    assert np.max(abs(raw)) < 0.1 and np.max(abs(order)) <= 1
    rescaled = matrix.copy()
    rescaled[:, 0] *= 100
    new_raw, new_order = mix_predictions(rescaled, [0.5, 0.5], dates, "rank")
    np.testing.assert_array_equal(order, new_order)
    assert not np.allclose(raw, new_raw)


def test_one_hot_anchors_and_future_changes_do_not_change_past_predictions():
    dates = np.array(["2020-01-02"] * 3 + ["2020-01-03"] * 3, dtype="datetime64[D]")
    matrix = np.array(
        [[0.1, 0.1], [0.1, -0.3], [0.4, 0.2], [-0.2, 0], [0.1, 0.2], [0.3, 0.1]]
    )
    raw, rank = mix_predictions(matrix, [1, 0], dates)
    np.testing.assert_array_equal(raw, matrix[:, 0])
    np.testing.assert_allclose(rank[:3], [-0.5, -0.5, 1])
    matrix[3:] *= -1e9
    later = mix_predictions(matrix, [1, 0], dates)
    np.testing.assert_array_equal(later[0][:3], raw[:3])
    np.testing.assert_array_equal(later[1][:3], rank[:3])


@pytest.mark.parametrize("weights", [[-0.1, 1.1], [0.4, 0.4], [np.nan, 0]])
def test_invalid_mixture_is_rejected(weights):
    with pytest.raises(ValueError):
        mix_predictions([[1, 2], [2, 1]], weights, ["2020-01-02"] * 2)


def oof_example():
    return dict(
        a=np.array([0.03, 0.01, -0.02, 0.04]),
        b=np.array([0.01, 0.01, -0.01, -0.02]),
        target=np.array([0.02, 0.015, -0.015, 0.01]),
        dates=np.array(["2019-01-02"] * 3 + ["2019-01-03"], dtype="datetime64[D]"),
        known=np.array(["2019-01-11"] * 3 + ["2019-01-14"], dtype="datetime64[D]"),
        model_cutoffs=np.array(["2019-01-01"] * 4, dtype="datetime64[D]"),
        cutoff="2020-01-01",
    )


def test_oof_weight_matches_independent_date_equal_bounded_optimization():
    data = oof_example()
    w, trace = fit_oof_pair(**data)
    sample_weights = np.array([1 / 6] * 3 + [0.5])
    a, b, y = data["a"], data["b"], data["target"]
    d2 = sample_weights @ ((a - b) ** 2)
    f = (
        lambda z: sample_weights @ ((z * a + (1 - z) * b - y) ** 2)
        + 0.1 * d2 * (z - 0.5) ** 2
    )
    oracle = minimize_scalar(
        f, bounds=(0.1, 0.9), method="bounded", options={"xatol": 1e-12}
    )
    assert w == pytest.approx(oracle.x, abs=1e-7)
    assert trace["objective"] == pytest.approx(oracle.fun, abs=1e-12)
    assert trace["days"] == 2 and trace["rows"] == 4


def test_future_oof_labels_and_forecasts_cannot_affect_current_weight():
    data = oof_example()
    expected = fit_oof_pair(**data)[0]
    changed = {
        k: np.append(v, 0.0) if k in ["a", "b", "target"] else v
        for k, v in data.items()
    }
    for field, value in [
        ("dates", "2020-01-02"),
        ("known", "2020-01-13"),
        ("model_cutoffs", "2020-01-01"),
    ]:
        changed[field] = np.append(data[field], np.datetime64(value))
    for value in [1e20, -1e20, np.nan]:
        changed["target"][-1] = value
        changed["a"][-1] = -1e20
        changed["b"][-1] = 1e20
        assert fit_oof_pair(**changed)[0] == expected
    # A label known exactly at the outer cutoff is also excluded.
    changed["dates"][-1] = np.datetime64("2019-12-31")
    changed["known"][-1] = np.datetime64("2020-01-01")
    assert fit_oof_pair(**changed)[0] == expected


def test_resubstitution_or_future_base_model_is_rejected():
    data = oof_example()
    data["model_cutoffs"][0] = np.datetime64("2020-01-01")
    with pytest.raises(ValueError, match="future/resubstitution"):
        fit_oof_pair(**data)
    data = oof_example()
    data["known"][:] = np.datetime64("2020-01-01")
    with pytest.raises(ValueError, match="immature"):
        fit_oof_pair(**data)


def test_unidentifiable_components_retain_equal_prior():
    data = oof_example()
    data["b"] = data["a"].copy()
    assert fit_oof_pair(**data)[0] == 0.5


def test_design_has_all_80_accounts_with_identical_execution_settings():
    from research_model_ensemble_v36 import CFG, policies

    static, rows = policies(False)
    continuous, crows = policies(True)
    assert len(static) * len(CFG["folds"]) + len(continuous) == 80
    assert len(rows) == 10 and len(crows) == 30
    for p in [*static.values(), *continuous.values()]:
        assert p["sleeves"] == 5 and p["initial_cash_cny"] == 100000000
        assert (
            p["execution_cash_mode"] == "window_start"
            and p["max_participation"] == 0.05
        )
        if p.get("weighting") == "joint_cash_qp":
            assert p["output_transform"] == "raw" and p["weight_score_source"].endswith(
                "_raw"
            )
