"""Conditional whole-account risk with four sleeves held fixed.

The objective divided by the refreshing sleeve's account fraction f is
K/f * [(h+f*w)' diag(r^2) (h+f*w) + ms^2*(beta_h+f*b'w)^2]
- alpha'w + tau*|w-p|_1. Terms independent of w are omitted.
This is not a simultaneous reoptimization of all five sleeves.
"""
import numpy as np
from scipy.stats import rankdata
from .convex_risk_weights import minimum_beta


def account_risk_weights(score, beta, residual_sigma, market_sigma, previous,
                         other_weights, other_beta, *, sleeve_fraction=.2,
                         account_beta_cap=False, risk_aversion=10., alpha_scale=.002,
                         turnover_cost=.0015, beta_cap=.65, name_cap=.03):
    arrays = [np.asarray(v, float) for v in
              (score, beta, residual_sigma, previous, other_weights)]
    n = len(arrays[0])
    if not n or any(a.shape != (n,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Invalid conditional account-risk inputs')
    if not (0 < sleeve_fraction <= 1 and np.isfinite(other_beta)
            and risk_aversion > 0 and alpha_scale > 0 and turnover_cost >= 0
            and 0 < name_cap <= 1 and np.isfinite(market_sigma)):
        raise ValueError('Invalid conditional account-risk parameters')
    s, b, r, p, h = arrays
    if (h < 0).any():
        raise ValueError('Fixed other sleeves must be long-only')
    b = np.clip(b, -1, 3); r = np.clip(r, .005, .15); p = np.maximum(p, 0)
    f = float(sleeve_fraction); k = risk_aversion * 5
    ms = float(np.clip(market_sigma, .003, .04)); m = k * ms * ms
    cap = max(name_cap, 1 / n); floor = minimum_beta(b, cap)
    requested = (beta_cap - other_beta) / f if account_beta_cap else beta_cap
    limit = max(requested, floor + 1e-5)
    diagonal = 2 * k * f * r * r
    alpha = alpha_scale * (2 * (rankdata(s) - 1) / max(1, n - 1) - 1)
    alpha = alpha - 2 * k * r * r * h
    tau = turnover_cost

    def at_duals(gamma, lam):
        center = (alpha - lam - gamma * b) / diagonal
        w = np.where(center > p + tau / diagonal, center - tau / diagonal,
                     np.where(center < p - tau / diagonal, center + tau / diagonal, p))
        return np.clip(w, 0, cap)

    def allocation(gamma):
        bound = float(np.max(abs(alpha - gamma * b)) + np.max(diagonal)
                      * (max(cap, float(p.max())) + 1) + tau + 1)
        lo, hi = -bound, bound
        for _ in range(65):
            mid = (lo + hi) / 2
            if at_duals(gamma, mid).sum() > 1: lo = mid
            else: hi = mid
        lam = (lo + hi) / 2
        return at_duals(gamma, lam), lam

    lo = 2 * m * (other_beta + f * float(b.min()))
    hi = 2 * m * (other_beta + f * float(b.max()))
    for _ in range(65):
        gamma = (lo + hi) / 2; w, lam = allocation(gamma)
        if gamma < 2 * m * (other_beta + f * float(b @ w)): lo = gamma
        else: hi = gamma
    gamma = (lo + hi) / 2; w, lam = allocation(gamma); active = False
    if b @ w > limit + 1e-10:
        active = True; lo = 2 * m * (other_beta + f * limit)
        hi = max(lo + .001, .01)
        for _ in range(60):
            probe, _ = allocation(hi)
            if b @ probe <= limit: break
            hi = 2 * hi + .01
        else: raise ValueError('Cannot bracket conditional beta constraint')
        for _ in range(70):
            mid = (lo + hi) / 2; probe, _ = allocation(mid)
            if b @ probe > limit: lo = mid
            else: hi = mid
        gamma = hi; w, lam = allocation(gamma)
    eta = gamma - 2 * m * (other_beta + f * float(b @ w))
    gradient = diagonal * w + gamma * b + lam - alpha
    moved = w != p
    reduced = gradient + tau * np.sign(w - p)
    violation = np.where(moved, abs(reduced), np.maximum(abs(gradient) - tau, 0))
    violation = np.where(w <= 1e-10, np.maximum(-reduced, 0), violation)
    violation = np.where(w >= cap - 1e-10, np.maximum(reduced, 0), violation)
    # At an unmoved bound, select any L1 subgradient in [-tau,tau].
    violation = np.where((w == p) & (w <= 1e-10), np.maximum(-gradient - tau, 0), violation)
    violation = np.where((w == p) & (w >= cap - 1e-10), np.maximum(gradient - tau, 0), violation)
    error = float(violation.max())
    if (abs(w.sum() - 1) > 1e-8 or w.min() < 0 or w.max() > cap + 1e-8
            or b @ w > limit + 1e-7 or error > 1e-7 or eta < -1e-7
            or abs(eta * (float(b @ w) - limit)) > 1e-7
            or (not active and abs(eta) > 1e-7)):
        raise ValueError('Conditional account-risk primal/KKT checks failed')
    return w, dict(sum_weight=float(w.sum()), max_weight=float(w.max()),
        portfolio_beta=float(b @ w), enforced_beta_cap=limit,
        minimum_feasible_beta=floor, beta_cap_relaxed=bool(floor > requested),
        turnover_l1=float(abs(w-p).sum()), positive_names=int((w>1e-5).sum()),
        candidate_names=n, solver_status='conditional_account_dual_KKT_verified',
        market_sigma=ms, lambda_budget=lam, gamma_market=gamma, eta_beta=eta,
        kkt_free_max_error=error, kkt_all_max_error=error, sleeve_fraction=f,
        fixed_other_beta=float(other_beta), projected_account_beta=float(other_beta+f*(b@w)),
        account_beta_cap=bool(account_beta_cap), fixed_selected_weight=float(h.sum()))
