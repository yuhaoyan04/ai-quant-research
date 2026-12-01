from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_close5d_portfolio_loss import portfolio_objective


@pytest.mark.parametrize("mode", ["sharpe", "downside"])
def test_portfolio_surrogate_gradient_matches_finite_differences(mode):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 5))
    y = rng.normal(0.001, 0.03, size=60)
    y[:20] -= 0.02
    theta = rng.normal(0, 0.1, size=5)
    starts = np.array([0, 20, 35])
    counts = np.array([20, 15, 25])
    args = (x, y, starts, counts, mode, 0.01)
    error = check_grad(
        lambda p: portfolio_objective(p, *args)[0],
        lambda p: portfolio_objective(p, *args)[1],
        theta,
    )
    assert error < 1e-5


def test_downside_objective_has_a_finite_gradient_when_every_day_is_profitable():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(20, 3))
    y = rng.uniform(0.01, 0.03, 20)
    theta = np.array([0.1, -0.1, 0.05])
    args = (x, y, np.array([0, 10]), np.array([10, 10]), "downside", 0.01)
    value, gradient = portfolio_objective(theta, *args)
    step = 1e-6
    numeric = []
    for i in range(len(theta)):
        delta = np.zeros(len(theta))
        delta[i] = step
        numeric.append(
            (
                portfolio_objective(theta + delta, *args)[0]
                - portfolio_objective(theta - delta, *args)[0]
            )
            / (2 * step)
        )
    assert np.isfinite(value)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-6, atol=1e-6)
