"""Tests of interval alpha utility, its cone scaling and funded portfolio constraints."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

from index_research.optimizer import solve_consensus
from index_research.constraints import solve_guarded


def setup_account():
    n = 200
    benchmark = np.full(n, 1 / n)
    means = np.zeros(n)
    means[:4] = [0.012, -0.010, 0.008, -0.008]
    return dict(
        b=benchmark,
        current=benchmark.copy(),
        alpha=means,
        h=np.eye(3)[np.arange(n) % 3],
        beta=np.ones(n),
        root=np.full((1, n), 0.007),
        d=np.full(n, 0.0002),
        adv=np.full(n, 2e8),
        vol=np.full(n, 0.017),
        nav=1e9,
        base_fee=0.0006887,
        stamp_fee=0.001,
    )


def solve(case, radius, form="soc"):
    weight, status, proof = solve_consensus(
        **case, alpha_uncertainty=radius, cone_form=form
    )
    assert status in {"Solved", "AlmostSolved"}
    return weight, proof


def test_identical_forecasts_reduce_exactly_to_original_guard():
    case = setup_account()
    left = case["alpha"].copy()
    right = left.copy()
    case["alpha"] = 0.5 * (left + right)
    w, proof = solve(case, 0.5 * np.abs(left - right))
    reference, status, oldproof = solve_guarded(**case)
    assert status in {"Solved", "AlmostSolved"}
    np.testing.assert_array_equal(w, reference)
    assert proof["objective_value"] == oldproof["objective_value"]
    assert proof["alpha_uncertainty_penalty"] == 0


def test_box_corners_match_solver_objective_for_signed_active_positions():
    case = setup_account()
    radius = np.zeros_like(case["alpha"])
    radius[:4] = [0.002, 0.002, 0.009, 0.009]
    w, proof = solve(case, radius)
    a = w - case["b"]
    assert a[0] > 0.001 and a[1] < -0.001
    worst = min(
        (case["alpha"] + np.r_[radius[:4] * signs, radius[4:]]) @ a
        for signs in product([-1, 1], repeat=4)
    )
    np.testing.assert_allclose(
        case["alpha"] @ a - proof["alpha_uncertainty_penalty"], worst, atol=1e-15
    )
    var = np.square(case["root"] @ a).sum() + case["d"] @ a**2
    # Current stock weights equal the benchmark, so the sell-duty objective constant is zero.
    objective = 25 * var - worst + proof["expected_cost"]
    np.testing.assert_allclose(
        proof["objective_value"] / 1e4, objective, rtol=0, atol=1e-8
    )
    original, _ = solve(case, np.zeros_like(radius))
    assert np.abs(a[2:4]).sum() < 0.02 * np.abs((original - case["b"])[2:4]).sum()


@pytest.mark.parametrize(
    "radius",
    [
        np.full(200, -0.01),
        np.full(200, np.nan),
        np.full(200, np.inf),
        np.zeros(199),
        np.zeros((200, 1)),
        0.0,
    ],
)
def test_reject_bad_uncertainty(radius):
    with pytest.raises(ValueError, match="alpha_uncertainty"):
        solve_consensus(**setup_account(), alpha_uncertainty=radius)


def test_both_cones_fund_actual_fees_and_keep_risk_cap():
    case = setup_account()
    radius = 0.2 * np.abs(case["alpha"])
    objectives = []
    for form in ["soc", "power"]:
        w, proof = solve(case, radius, form)
        a = w - case["b"]
        trade = w - case["current"]
        impact = 0.5 * case["vol"] * np.sqrt(case["nav"] / case["adv"])
        fee = (
            case["base_fee"] * np.abs(trade).sum()
            + case["stamp_fee"] * np.maximum(-trade, 0).sum()
            + impact @ np.abs(trade) ** 1.5
        )
        risk = np.square(case["root"] @ a).sum() + case["d"] @ a**2
        assert np.sqrt(252 * risk) <= 0.0064 + 2e-6 and w.sum() + fee <= 1 + 2e-6
        assert proof["cone_form"] == form and proof["economic_objective_gap"] <= 1e-8
        np.testing.assert_allclose(fee, proof["expected_cost"], atol=1e-14)
        objectives.append(25 * risk - case["alpha"] @ a + radius @ np.abs(a) + fee)
    np.testing.assert_allclose(objectives[0], objectives[1], rtol=0, atol=1e-8)


def test_locked_outside_name_infeasible_preserves_retain_signal():
    case = setup_account()
    case["b"][0] = 0
    case["b"][1] += 0.005
    locked = np.arange(len(case["b"])) == 0
    w, reason, _ = solve_consensus(
        **case, alpha_uncertainty=np.abs(case["alpha"]), locked=locked
    )
    assert w is None and reason == "locked_name_infeasible"
