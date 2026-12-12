import numpy as np
import pytest

from quant_research.convex_risk_weights import minimum_beta
from quant_research.dated_cost_solver_v102 import solve as solve_scaled
from quant_research.dated_cost_weights_v100 import solve as solve_reference


@pytest.mark.parametrize("power", [None, np.array([0.0015, 0.0015])])
def test_scaled_solver_matches_small_linear_and_power_cases(power):
    alpha = np.array([0.0, 0.01])
    beta = np.zeros(2)
    cov = np.eye(2) * 0.0004
    previous = np.array([1.0, 0.0])
    buy = np.full(2, 0.0005)
    sell = np.full(2, 0.0015)

    reference, ref_info = solve_reference(
        alpha, beta, cov, previous, buy, sell, power=power, name_cap=1.0
    )
    scaled, scaled_info = solve_scaled(
        alpha, beta, cov, previous, buy, sell, power=power, name_cap=1.0
    )
    np.testing.assert_allclose(scaled, reference, atol=2e-6, rtol=0)
    assert scaled_info["kkt_stationarity"] < 2e-7
    assert scaled_info["kkt_primal"] < 2e-7
    assert scaled_info["kkt_cone"] < 2e-7
    assert scaled_info["kkt_complementarity"] < 2e-7
    assert scaled_info["cost_epigraph_error"] < 2e-7
    assert abs(scaled_info["expected_cost_fraction"] - ref_info["expected_cost_fraction"]) < 2e-7


@pytest.mark.parametrize("power", [None, np.array([0.001, 0.0015, 0.002, 0.0012])])
def test_scaled_solver_matches_negative_previous_and_near_minimum_beta(power):
    alpha = np.array([0.006, 0.004, -0.002, -0.005])
    beta = np.array([-0.9, -0.3, 0.7, 1.0])
    cov = np.diag([0.0004, 0.0005, 0.0007, 0.0008]) + 0.0001 * np.outer(beta, beta)
    previous = np.array([-0.12, 0.12, 0.04, -0.03])
    buy = np.array([0.0005, 0.0006, 0.0005, 0.0007])
    sell = np.array([0.0015, 0.0014, 0.0016, 0.0015])
    cap = 0.5
    floor = minimum_beta(beta, cap)

    reference, ref_info = solve_reference(
        alpha, beta, cov, previous, buy, sell, power=power,
        extra_smoothing=0.0005 if power is not None else 0.0,
        name_cap=cap, beta_cap=floor,
    )
    scaled, scaled_info = solve_scaled(
        alpha, beta, cov, previous, buy, sell, power=power,
        extra_smoothing=0.0005 if power is not None else 0.0,
        name_cap=cap, beta_cap=floor,
    )
    assert previous.min() < 0
    assert scaled_info["enforced_beta_cap"] == pytest.approx(floor + 1e-5)
    np.testing.assert_allclose(scaled, reference, atol=5e-6, rtol=0)
    assert scaled_info["kkt_stationarity"] < 2e-7
    assert scaled_info["kkt_primal"] < 2e-7
    assert scaled_info["kkt_cone"] < 2e-7
    assert scaled_info["kkt_complementarity"] < 2e-7
    assert scaled_info["cost_epigraph_error"] < 2e-7
    assert abs(scaled_info["expected_cost_fraction"] - ref_info["expected_cost_fraction"]) < 5e-7
