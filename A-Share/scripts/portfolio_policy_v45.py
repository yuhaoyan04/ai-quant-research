"""Causal return-unit membership and sparse receding-horizon sleeve allocation."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
import osqp


@dataclass
class Plan:
    weights: np.ndarray
    status: str
    budget: float
    residual: float
    swaps: int = 0
    retries: int = 0


def incremental_alpha(mu5, horizon, rho=1.0):
    mu = np.asarray(mu5, float)
    if horizon not in range(1, 6) or not 0 <= rho <= 1 or not np.isfinite(mu).all():
        raise ValueError("Finite alpha, horizon 1/5 and causal persistence required")
    if horizon == 1:
        return mu[None, :]
    profile = rho ** np.arange(horizon)
    return profile[:, None] * mu[None, :] / profile.sum()


def economic_members(
    names,
    old_names,
    mu,
    beta,
    residual,
    portfolio_weights,
    portfolio_beta,
    market_variance,
    buy_cost,
    sell_cost,
    *,
    count=200,
    weight=0.00099,
    risk_aversion=4.0,
):
    """Greedy equal-budget replacements; never replace on score gap alone."""
    names = list(names)
    n = len(names)
    arrays = [
        np.asarray(x, float)
        for x in (mu, beta, residual, portfolio_weights, buy_cost, sell_cost)
    ]
    if any(a.shape != (n,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Aligned causal replacement inputs required")
    mu, beta, residual, w, bc, sc = arrays
    index = {sid: i for i, sid in enumerate(names)}
    chosen = [index[sid] for sid in old_names if sid in index][:count]
    chosen_set = set(chosen)
    # Restore vacant budget first. Cash cannot be used to inflate the objective.
    for i in sorted(range(n), key=lambda i: (-mu[i], names[i])):
        if len(chosen) >= count:
            break
        if i not in chosen_set:
            chosen.append(i)
            chosen_set.add(i)
    swaps = 0
    for _ in range(count):
        incoming = np.array([i for i in range(n) if i not in chosen_set], int)
        if not len(incoming) or not chosen:
            break
        outgoing = np.array(chosen, int)
        delta_beta = beta[incoming, None] - beta[outgoing][None, :]
        var_delta = (
            2 * weight * portfolio_beta * delta_beta * market_variance
            + weight**2 * delta_beta**2 * market_variance
            + 2
            * weight
            * (
                residual[incoming, None] * w[incoming, None]
                - residual[outgoing][None, :] * w[outgoing][None, :]
            )
            + weight**2 * (residual[incoming, None] + residual[outgoing][None, :])
        )
        gains = (
            weight
            * (
                mu[incoming, None]
                - mu[outgoing][None, :]
                - bc[incoming, None]
                - sc[outgoing][None, :]
            )
            - 0.5 * risk_aversion * 5 * var_delta
        )
        i, j = np.unravel_index(np.argmax(gains), gains.shape)
        if gains[i, j] <= 1e-12:
            break
        buy, sell = incoming[i], outgoing[j]
        chosen[chosen.index(sell)] = buy
        chosen_set.remove(sell)
        chosen_set.add(buy)
        w = w.copy()
        w[buy] += weight
        w[sell] -= weight
        portfolio_beta += weight * (beta[buy] - beta[sell])
        swaps += 1
    return [names[i] for i in chosen], swaps


def solve_sleeve(
    mu5,
    old,
    passive,
    beta,
    residual,
    market_variance,
    buy_cost,
    sell_cost,
    impact_quadratic,
    *,
    budget,
    upper,
    capacity=None,
    horizon=1,
    rho=1.0,
    risk_aversion=4.0,
    passive_beta=0.0,
    holding_days=5,
):
    """Sparse convex plan: w[k], buy[k], sell[k], beta exposure[k].

    All weights are fractions of TOTAL NAV. Capacity and mu are supplied from
    historical inputs; no future bar is accepted. A common feasible budget is
    fixed before minimizing costs/risk; holding that first solution makes all
    later steps feasible. Returns first-step target only.
    """
    mu, old, passive, beta, res, bc, sc, k, upper = [
        np.asarray(a, float)
        for a in (
            mu5,
            old,
            passive,
            beta,
            residual,
            buy_cost,
            sell_cost,
            impact_quadratic,
            upper,
        )
    ]
    n = len(mu)
    H = horizon
    if (
        not n
        or any(
            a.shape != (n,) or not np.isfinite(a).all()
            for a in (old, passive, beta, res, bc, sc, k, upper)
        )
        or (old < 0).any()
        or (upper < 0).any()
        or (res < 0).any()
        or min(market_variance, budget) < 0
    ):
        raise ValueError("Finite nonnegative portfolio inputs required")
    alpha = incremental_alpha(mu, H, rho)
    cap = (
        np.full(n, np.inf)
        if capacity is None
        else np.maximum(np.asarray(capacity, float), 0)
    )
    if cap.shape != (n,) or np.isnan(cap).any():
        raise ValueError("Invalid historical capacities")
    lower = np.maximum(0, old - cap)
    ceiling = np.maximum(lower, np.minimum(upper, old + cap))
    chosen_budget = max(float(lower.sum()), min(budget, float(ceiling.sum())))
    # Upper bound can only be exceeded to retain stocks that cannot be sold.
    name_upper = np.maximum(upper, lower)
    size = H * (3 * n + 1)
    block = 3 * n + 1
    rows = []
    cols = []
    values = []
    lo = []
    hi = []

    def row(entries, l, u):
        j = len(lo)
        for col, val in entries:
            rows.append(j)
            cols.append(col)
            values.append(val)
        lo.append(l)
        hi.append(u)

    diag = np.zeros(size)
    linear = np.zeros(size)
    risk_horizon = holding_days if H == 1 else 1
    for h in range(H):
        off = h * block
        w = off
        buy = off + n
        sell = off + 2 * n
        factor = off + 3 * n
        diag[w : w + n] = risk_aversion * risk_horizon * res + 1e-9
        diag[buy : buy + n] = 2 * k + 1e-9
        diag[sell : sell + n] = 2 * k + 1e-9
        diag[factor] = risk_aversion * risk_horizon * market_variance + 1e-9
        linear[w : w + n] = -alpha[h] + risk_aversion * risk_horizon * res * passive
        linear[buy : buy + n] = bc
        linear[sell : sell + n] = sc
        linear[factor] = risk_aversion * risk_horizon * market_variance * passive_beta
        for i in range(n):
            entries = [(w + i, 1), (buy + i, -1), (sell + i, 1)]
            if h:
                entries.append((w - block + i, -1))
                value = 0
            else:
                value = old[i]
            row(entries, value, value)
            row([(w + i, 1)], 0, name_upper[i])
            row([(buy + i, 1)], 0, cap[i])
            row([(sell + i, 1)], 0, cap[i])
        row([(w + i, 1) for i in range(n)], chosen_budget, chosen_budget)
        row([(factor, 1)] + [(w + i, -beta[i]) for i in range(n)], 0, 0)
    A = sparse.csc_matrix((values, (rows, cols)), shape=(len(lo), size))
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.diags(diag * 1e4, format="csc"),
        q=linear * 1e4,
        A=A,
        l=np.array(lo),
        u=np.array(hi),
        verbose=False,
        eps_abs=2e-7,
        eps_rel=2e-7,
        max_iter=6000,
        polishing=True,
    )
    out = solver.solve(raise_error=False)
    retries = 0
    if out.info.status_val not in (1, 2) or out.info.prim_res > 2e-6:
        solver.update_settings(
            max_iter=24000, adaptive_rho_interval=25, eps_abs=2e-7, eps_rel=2e-7
        )
        out = solver.solve(raise_error=False)
        retries = 1
    if out.info.status_val not in (1, 2) or out.info.prim_res > 2e-6:
        # Deterministic feasible fallback preserves maximum attainable budget.
        weights = lower.copy()
        room = ceiling - weights
        for i in np.argsort(-mu, kind="stable"):
            delta = min(room[i], max(0, chosen_budget - weights.sum()))
            weights[i] += delta
        return Plan(
            weights,
            "fallback:" + out.info.status,
            chosen_budget,
            float(out.info.prim_res),
            retries=retries,
        )
    weights = np.clip(out.x[:n], lower, ceiling)
    gap = chosen_budget - weights.sum()
    if abs(gap) > 1e-10:
        room = (ceiling - weights) if gap > 0 else (weights - lower)
        for i in np.argsort(-room):
            shift = np.sign(gap) * min(room[i], abs(gap))
            weights[i] += shift
            gap -= shift
            if abs(gap) < 1e-10:
                break
    return Plan(
        weights,
        out.info.status,
        chosen_budget,
        float(out.info.prim_res),
        retries=retries,
    )
