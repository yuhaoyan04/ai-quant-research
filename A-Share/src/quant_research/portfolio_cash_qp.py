"""A convex long-only sleeve allocation with explicit cash and actual holdings."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class AllocationResult:
    weights: np.ndarray
    status: str
    primal_residual: float
    dual_residual: float
    objective: float
    iterations: int
    fallback: bool
    retries: int = 0


def solve_cash_allocation(
    mu,
    covariance,
    passive_gradient,
    previous,
    *,
    risk_aversion=4.0,
    sleeve_fraction=0.2,
    buy_cost=0.0015,
    sell_cost=0.0015,
    capacity=None,
    buying_cash=None,
    fully_invested=False,
    name_limit=None,
    liquidity_penalty=0.001
):
    """Weights are fractions of the chosen sleeve budget; risk is account-wide.

    Cash is 1-sum(weights). b/s are positive purchase/sale changes and only b
    consumes window-start buying power; sales are not spent in the same bar.
    """
    import osqp

    mu = np.asarray(mu, float)
    old = np.asarray(previous, float)
    g = np.asarray(passive_gradient, float)
    cov = np.asarray(covariance, float)
    n = len(mu)
    if not n:
        return AllocationResult(np.empty(0), "empty", 0.0, 0.0, 0.0, 0, False)
    if (
        mu.shape != old.shape
        or mu.shape != g.shape
        or cov.shape != (n, n)
        or not all(np.isfinite(a).all() for a in [mu, old, g, cov])
        or (old < 0).any()
        or risk_aversion <= 0
        or not 0 < sleeve_fraction <= 1
    ):
        raise ValueError("Invalid causal portfolio inputs")
    cap = (
        np.full(n, 1.0)
        if capacity is None
        else np.maximum(np.asarray(capacity, float), 0)
    )
    if cap.shape != (n,) or not np.isfinite(cap).all():
        raise ValueError("Invalid capacity estimate")
    upper = (
        np.full(n, 2 / n)
        if name_limit is None
        else np.maximum(np.asarray(name_limit, float), 0)
    )
    if upper.shape != (n,) or not np.isfinite(upper).all():
        raise ValueError("Invalid stock limits")
    hard = buying_cash is not None
    if hard and (
        not np.isfinite(buying_cash) or buying_cash < 0 or old.sum() > 1 + 1e-8
    ):
        raise ValueError("Invalid cash-aware holdings")
    lower = np.maximum(0, old - cap) if hard else np.zeros(n)
    if hard:
        upper = np.maximum(lower, np.minimum(upper, old + cap))
    # Existing positions that cannot be reduced within forecast capacity may
    # exceed the nominal name limit. Preserve those unavoidable carried risks.
    B = np.broadcast_to(np.asarray(buy_cost, float), (n,))
    S = np.broadcast_to(np.asarray(sell_cost, float), (n,))
    if (B < 0).any() or (S < 0).any() or not np.isfinite(B + S).all():
        raise ValueError("Nonnegative expected costs required")
    diagonal = 2 * liquidity_penalty / np.maximum(cap, 0.002)
    H = risk_aversion * sleeve_fraction * (cov + cov.T) / 2 + np.eye(n) * 1e-10
    P = (
        sparse.block_diag(
            [sparse.csc_matrix(H), sparse.diags(diagonal), sparse.diags(diagonal)],
            format="csc",
        )
        * 10000
    )
    q = np.r_[risk_aversion * g - mu, B, S] * 10000
    I = sparse.eye(n, format="csc")
    Z = sparse.csc_matrix((n, n))
    A = sparse.vstack(
        [
            sparse.hstack([I, -I, I]),
            sparse.eye(3 * n),
            sparse.csc_matrix(np.r_[np.ones(n), np.zeros(2 * n)][None, :]),
            sparse.csc_matrix(np.r_[np.zeros(n), np.ones(n), np.zeros(n)][None, :]),
        ],
        format="csc",
    )
    l = np.r_[old, lower, np.zeros(2 * n), 1.0 if fully_invested else 0.0, 0.0]
    u = np.r_[
        old,
        upper,
        np.full(2 * n, np.inf),
        1.0,
        np.inf if buying_cash is None else buying_cash,
    ]
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.triu(P).tocsc(),
        q=q,
        A=A,
        l=l,
        u=u,
        verbose=False,
        eps_abs=1e-7,
        eps_rel=1e-7,
        max_iter=5000,
        polishing=True,
        adaptive_rho=True,
    )
    start = np.minimum(np.maximum(old, lower), upper)
    solver.warm_start(
        x=np.r_[start, np.maximum(start - old, 0), np.maximum(old - start, 0)]
    )
    r = solver.solve(raise_error=False)
    retries = 0
    if r.info.status_val not in [1, 2] or r.info.prim_res > 1e-6:
        solver.update_settings(
            max_iter=20000, eps_abs=5e-7, eps_rel=5e-7, adaptive_rho_interval=25
        )
        r = solver.solve(raise_error=False)
        retries = 1
    good = r.info.status_val in [1, 2] and r.x is not None
    if good:
        w = r.x[:n]
        good = (
            np.isfinite(w).all()
            and w.min() >= -2e-6
            and (w <= upper + 2e-6).all()
            and (w >= lower - 2e-6).all()
            and w.sum() <= 1 + 2e-6
            and (not fully_invested or abs(w.sum() - 1) < 2e-6)
            and (
                buying_cash is None
                or np.maximum(w - old, 0).sum() <= buying_cash + 2e-6
            )
        )
    if not good:
        if fully_invested:
            # Feasible bounded uniform fallback; never report it as an optimum.
            if upper.sum() < 1 - 1e-9:
                raise ValueError("Infeasible fully invested stock caps")
            left, right = 0.0, max(1.0, 1 / max(upper.min(), 1e-9))
            for _ in range(70):
                mid = (left + right) / 2
                if np.minimum(mid, upper).sum() < 1:
                    left = mid
                else:
                    right = mid
            w = np.minimum((left + right) / 2, upper)
        else:
            w = np.minimum(np.maximum(old, lower), upper)
    w = np.maximum(w, 0)
    if w.sum() > 1:
        w /= w.sum()
    objective = float(
        -mu @ w
        + 0.5 * risk_aversion * sleeve_fraction * w @ cov @ w
        + risk_aversion * g @ w
        + B @ np.maximum(w - old, 0)
        + S @ np.maximum(old - w, 0)
        + liquidity_penalty * ((w - old) ** 2 / np.maximum(cap, 0.002)).sum()
    )
    return AllocationResult(
        w,
        r.info.status,
        float(r.info.prim_res),
        float(r.info.dual_res),
        objective,
        int(r.info.iter),
        not good,
        retries,
    )
