"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import clarabel
from scipy import sparse as sp


def solve_consensus(
    b,
    current,
    alpha,
    h,
    beta,
    root,
    d,
    adv,
    vol,
    nav,
    base_fee,
    stamp_fee,
    *,
    alpha_uncertainty,
    outside=None,
    locked=None,
    share=0.04,
    name=0.004,
    beta_limit=0.04,
    risk_cap=0.0064,
    cone_form="soc",
):
    b, current, alpha, beta, d, adv, vol = map(
        lambda x: np.asarray(x, float), (b, current, alpha, beta, d, adv, vol)
    )
    h = np.asarray(h, float)
    root = np.asarray(root, float)
    n = len(b)
    k = len(root)
    total = 4 * n + k
    uncertainty = np.asarray(alpha_uncertainty, dtype=float)
    if (
        uncertainty.shape != (n,)
        or not np.isfinite(uncertainty).all()
        or (uncertainty < 0).any()
    ):
        raise ValueError(
            "alpha_uncertainty must be a finite nonnegative vector matching the benchmark"
        )
    if outside is None:
        outside = b == 0
    if locked is None:
        locked = np.zeros(n, bool)
    if (
        not all(
            np.isfinite(x).all()
            for x in (b, current, alpha, h, beta, root, d, adv, vol)
        )
        or abs(b.sum() - 1) > 1e-8
        or (b < 0).any()
        or (current < 0).any()
        or current.sum() > 1 + 1e-8
    ):
        raise ValueError(
            "Finite, normalized benchmark and funded current account required"
        )
    a0 = 0
    u0 = n
    v0 = 2 * n
    z0 = 3 * n
    t0 = 3 * n + k
    eye = sp.eye(n, format="csc")
    one = sp.csc_matrix(np.ones((1, n)))

    def block(a=None, u=None, v=None, z=None, t=None, rows=None):
        values = [a, u, v, z, t]
        sizes = [n, n, n, k, n]
        rows = (
            next(x.shape[0] for x in values if x is not None) if rows is None else rows
        )
        return sp.hstack(
            [
                sp.csc_matrix((rows, size)) if x is None else sp.csc_matrix(x)
                for x, size in zip(values, sizes)
            ],
            format="csc",
        )

    equality = block(a=-root, z=sp.eye(k))
    upper = np.minimum(np.maximum(0.01, b) - b, name)
    lower = np.maximum(-b, -name)
    upper[outside] = np.minimum(upper[outside], current[outside])
    lower[locked] = np.maximum(lower[locked], current[locked] - b[locked])
    upper[locked] = np.minimum(upper[locked], current[locked] - b[locked])
    if (lower > upper + 1e-10).any():
        return None, "locked_name_infeasible", {}
    x = current - b
    turn_limit = 1.0 if current.sum() < 1e-8 else 0.15
    capacity = np.maximum(0, 0.05 * adv / nav)
    capacity[locked] = 0.0
    expo = np.vstack([h.T, beta])
    width = np.r_[np.full(h.shape[1], 0.016), beta_limit]
    # t is a rescaled impact epigraph; each s_i remains strictly positive for basket exits.
    scale = np.maximum(b, 0.0001)
    coeff = np.divide(
        0.5 * vol * np.sqrt(nav), np.sqrt(adv), out=np.zeros(n), where=adv > 0
    )
    impact = coeff * np.sqrt(scale)
    funding = block(
        a=(1 - stamp_fee / 2) * one,
        u=(base_fee + stamp_fee / 2) * one,
        t=impact[None, :],
    )
    limits = sp.vstack(
        [
            block(a=eye),
            block(a=-eye),
            block(a=eye, u=-eye),
            block(a=-eye, u=-eye),
            block(a=eye, v=-eye),
            block(a=-eye, v=-eye),
            block(u=eye),
            block(a=expo),
            block(a=-expo),
            block(a=one),
            block(a=-one),
            block(a=-one, v=one),
            block(u=one),
            funding,
        ],
        format="csc",
    )
    rhs = np.r_[
        upper,
        -lower,
        x,
        -x,
        np.zeros(2 * n),
        capacity,
        width,
        width,
        0.0,
        0.005,
        2 * share,
        2 * turn_limit,
        -stamp_fee * x.sum() / 2,
    ]
    risk = sp.vstack(
        [block(rows=1), block(a=-sp.diags(np.sqrt(d))), block(z=-sp.eye(k))],
        format="csc",
    )
    # (t_i, 100*s_i, u_i) in PowerCone(2/3), with all portfolio variables in percentage points.
    ri = np.r_[3 * np.arange(n), 3 * np.arange(n) + 2]
    ci = np.r_[t0 + np.arange(n), u0 + np.arange(n)]
    power = sp.csc_matrix((-np.ones(2 * n), (ri, ci)), shape=(3 * n, total))
    power_rhs = np.zeros(3 * n)
    power_rhs[1::3] = scale
    matrix = sp.vstack([equality, limits, risk, power], format="csc")
    rhs = np.r_[np.zeros(k), rhs, risk_cap / np.sqrt(252), np.zeros(n + k), power_rhs]
    penalty = 25.0
    P = sp.diags(
        np.r_[2 * penalty * d, np.zeros(2 * n), np.full(k, 2 * penalty), np.zeros(n)],
        format="csc",
    )
    # v bounds |w-b|; min_{alpha' in [alpha-uncertainty, alpha+uncertainty]} alpha'·a
    # equals alpha·a - uncertainty·|a|, including underweights. All alphas are in return units.
    q = np.r_[
        -alpha - stamp_fee / 2,
        np.full(n, base_fee + stamp_fee / 2),
        uncertainty,
        np.zeros(k),
        impact,
    ]
    cones = [
        clarabel.ZeroConeT(k),
        clarabel.NonnegativeConeT(limits.shape[0]),
        clarabel.SecondOrderConeT(1 + n + k),
    ]
    cones += [clarabel.PowerConeT(2 / 3) for _ in range(n)]
    if cone_form == "soc":
        # Exactly equivalent epigraph: u^2<=t*v and v^2<=(100*s)*u.
        # Hence u^3<=(100*s)*t^2, the same PowerCone(2/3) condition.
        previous_total = total
        total += n
        vaux = previous_total
        matrix = sp.hstack(
            [
                sp.vstack([equality, limits, risk], format="csc"),
                sp.csc_matrix((equality.shape[0] + limits.shape[0] + risk.shape[0], n)),
            ],
            format="csc",
        )
        rr = []
        cc = []
        vv = []
        soc_rhs = np.zeros(6 * n)
        for i in range(n):
            start = 6 * i
            for row, col, value in [
                (start, t0 + i, -1),
                (start, vaux + i, -1),
                (start + 1, u0 + i, -2),
                (start + 2, t0 + i, -1),
                (start + 2, vaux + i, 1),
                (start + 3, u0 + i, -1),
                (start + 4, vaux + i, -2),
                (start + 5, u0 + i, 1),
            ]:
                rr.append(row)
                cc.append(col)
                vv.append(value)
            soc_rhs[start + 3] = scale[i]
            soc_rhs[start + 5] = scale[i]
        soc = sp.csc_matrix((vv, (rr, cc)), shape=(6 * n, total))
        matrix = sp.vstack([matrix, soc], format="csc")
        rhs = np.r_[rhs[: -3 * n], soc_rhs]
        P = sp.block_diag([P, sp.csc_matrix((n, n))], format="csc")
        q = np.r_[q, np.zeros(n)]
        cones = [
            clarabel.ZeroConeT(k),
            clarabel.NonnegativeConeT(limits.shape[0]),
            clarabel.SecondOrderConeT(1 + n + k),
        ]
        cones += [clarabel.SecondOrderConeT(3) for _ in range(2 * n)]
    elif cone_form != "power":
        raise ValueError("Unknown exact impact cone representation")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.max_iter = 160
    settings.tol_feas = 1e-8
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-7

    def certified(result):
        return (
            str(result.status) in {"Solved", "AlmostSolved"}
            and max(result.r_prim, result.r_dual) <= 1e-7
            and abs(result.obj_val - result.obj_val_dual) / 1e4 <= 1e-8
        )

    result = clarabel.DefaultSolver(
        P, q * 100, matrix, rhs * 100, cones, settings
    ).solve()
    initial_status = str(result.status)
    retries = 0
    # Numerical retries preserve exactly the original objective and every constraint.
    # The fixed order was checked on archived failed inputs, never strategy returns.
    for equilibrate, step in [(False, 0.99), (False, 0.95), (True, 0.95), (False, 0.9)]:
        if certified(result):
            break
        settings.equilibrate_enable = equilibrate
        settings.max_step_fraction = step
        result = clarabel.DefaultSolver(
            P, q * 100, matrix, rhs * 100, cones, settings
        ).solve()
        retries += 1
    status = str(result.status)
    certificate = dict(
        cone_form=cone_form,
        numerical_retries=retries,
        initial_status=initial_status,
        primal_residual=float(result.r_prim),
        dual_residual=float(result.r_dual),
        objective_gap=float(abs(result.obj_val - result.obj_val_dual)),
        objective_value=float(result.obj_val),
        economic_objective_gap=float(abs(result.obj_val - result.obj_val_dual) / 1e4),
    )
    if not certified(result):
        return None, "uncertified_" + status, certificate
    a = np.asarray(result.x[:n]) / 100
    w = b + a
    trade = w - current
    expected_cost = (
        base_fee * np.abs(trade).sum()
        + stamp_fee * np.maximum(-trade, 0).sum()
        + coeff @ (np.abs(trade) ** 1.5)
    )
    te = np.sqrt(252 * (np.square(root @ a).sum() + d @ a**2))
    cash = 1 - w.sum()
    active_share = (np.abs(a).sum() + cash) / 2
    tol = 2e-6
    if (
        (a > upper + tol).any()
        or (a < lower - tol).any()
        or (np.abs(trade) > capacity + tol).any()
        or (np.abs(expo @ a) > width + tol).any()
        or cash < -tol
        or cash > 0.005 + tol
        or active_share > share + tol
        or np.abs(trade).sum() > 2 * turn_limit + tol
        or te > risk_cap + tol
        or w.sum() + expected_cost > 1 + tol
    ):
        return None, "constraint_audit_failed", {}
    diagnostics = dict(
        predicted_te=te,
        predicted_active_share=active_share,
        planned_cash=cash,
        expected_cost=expected_cost,
        funding_margin=1 - w.sum() - expected_cost,
        alpha_uncertainty_penalty=float(uncertainty @ np.abs(a)),
        **certificate,
    )
    return np.maximum(w, 0), status, diagnostics
