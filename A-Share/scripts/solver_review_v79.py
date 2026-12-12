"""Independent synthetic falsification of the frozen V78 long-weight solver."""
from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from quant_research.convex_risk_weights import risk_weights


def independent_oracle(score, beta, residual_sigma, market_sigma, previous):
    """Solve the same convex objective with an independent SLSQP epigraph."""
    n = len(score)
    cap, beta_cap = 0.03, 0.65
    alpha = 0.002 * (2 * (rankdata(score) - 1) / max(1, n - 1) - 1)
    diagonal = 20.0 * 5.0 * residual_sigma**2
    market_coefficient = 10.0 * 5.0 * market_sigma**2

    def objective(x):
        w, turnover = x[:n], x[n:]
        market_beta = beta @ w
        return -(alpha @ w - 0.5 * diagonal @ (w * w)
                 - market_coefficient * market_beta**2 - 0.0015 * turnover.sum())

    constraints = [
        {'type': 'eq', 'fun': lambda x: x[:n].sum() - 1.0},
        {'type': 'ineq', 'fun': lambda x: beta_cap - beta @ x[:n]},
        {'type': 'ineq', 'fun': lambda x: x[n:] - (x[:n] - previous)},
        {'type': 'ineq', 'fun': lambda x: x[n:] - (previous - x[:n])},
    ]
    initial = np.r_[np.full(n, 1.0 / n), np.zeros(n)]
    result = minimize(
        objective, initial, method='SLSQP', bounds=[(0.0, cap)] * n + [(0.0, None)] * n,
        constraints=constraints, options={'ftol': 1e-12, 'maxiter': 2000},
    )
    if not result.success:
        raise RuntimeError(f'independent SLSQP oracle failed: {result.message}')
    return result.x[:n], -float(result.fun), int(result.nit)


def audit():
    # Deterministic 40-name fixture: production 3% cap, 0.0015 turnover penalty,
    # heterogeneous known risk inputs, and a feasible 0.65 portfolio beta cap.
    n = 40
    i = np.arange(n, dtype=float)
    score = np.sin(i * 0.37) + i / n + 0.13 * np.cos(i * 0.11)
    beta = 0.25 + 0.85 * ((i * 17 % n) / (n - 1))
    residual_sigma = 0.012 + 0.045 * ((i * 13 % n) / (n - 1))
    previous = np.full(n, 1.0 / n)
    market_sigma = 0.018
    weights, info = risk_weights(score, beta, residual_sigma, market_sigma, previous)
    oracle_weights, oracle_objective, iterations = independent_oracle(
        score, beta, residual_sigma, market_sigma, previous
    )
    alpha = 0.002 * (2 * (rankdata(score) - 1) / (n - 1) - 1)
    diagonal = 100.0 * residual_sigma**2
    market_coefficient = 50.0 * market_sigma**2

    def utility(w):
        return float(alpha @ w - 0.5 * diagonal @ (w * w)
                     - market_coefficient * (beta @ w)**2
                     - 0.0015 * np.abs(w - previous).sum())

    production_utility = utility(weights)
    oracle_gap = oracle_objective - production_utility
    if abs(weights.sum() - 1) > 1e-8 or weights.min() < -1e-9 or weights.max() > 0.03 + 1e-8:
        raise AssertionError('production weights violate budget or name cap')
    if beta @ weights > 0.65 + 1e-7:
        raise AssertionError('production weights violate feasible beta cap')
    if abs(oracle_gap) > 2e-7:
        raise AssertionError(f'production utility is below independent oracle by {oracle_gap:.3g}')
    return {
        'status': 'PASS', 'fixture': 'deterministic_synthetic_40_names',
        'production_objective': production_utility, 'oracle_objective': oracle_objective,
        'oracle_minus_production': oracle_gap, 'max_weight': float(weights.max()),
        'weight_sum': float(weights.sum()), 'portfolio_beta': float(beta @ weights),
        'oracle_weight_max_abs_difference': float(np.max(np.abs(weights - oracle_weights))),
        'oracle_iterations': iterations, 'production_diagnostics': info,
        'pre2025_or_reserved_outcomes_read': False,
    }


def main():
    print(json.dumps(audit(), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
