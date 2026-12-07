"""Conditional historical research: constrained targets and paired, calendar-aligned metrics.

This module never promotes reconstructed weights to point-in-time trading evidence.
"""

import clarabel
import numpy as np
import pandas as pd
from scipy import sparse


def expanding_variance_calibration(forecasts,requests):
    """One-sided variance calibration using only fully matured earlier fixed-book windows."""
    if (forecasts.trade_date.duplicated().any() or requests.trade_date.duplicated().any()
            or not requests.risk_date.lt(requests.trade_date).all()
            or not forecasts.label_end.ge(forecasts.trade_date).all()
            or not np.isfinite(forecasts[['forecast_variance','realized_variance']]).all(axis=None)
            or not forecasts[['forecast_variance','realized_variance']].gt(0).all(axis=None)):
        raise ValueError('Unique dated positive variance observations are required')
    rows=[]
    for request in requests.sort_values('trade_date').itertuples(index=False):
        past=forecasts.loc[forecasts.label_end.lt(request.risk_date)]
        multiplier=max(1.,past.realized_variance.sum()/past.forecast_variance.sum()) if len(past) else 1.
        rows.append(dict(trade_date=request.trade_date,risk_date=request.risk_date,
            variance_multiplier=float(multiplier),matured_windows=len(past),
            latest_label_end=past.label_end.max() if len(past) else None))
    return pd.DataFrame(rows)


def cost_project_target(benchmark, desired_active, current, industry, beta, factor_root,
                        specific_variance, trade_cost, *, retention_bp=3., risk_cap=.008,
                        neutral_exposure=None, risk_penalty_bp=0., impact_cost=None):
    """Convex projection retaining a signal while charging estimated absolute trade costs.

    Minimize R * sum((a-a*)**2/b) / sum(a* **2/b) + c @ abs(b+a-current),
    subject to the common long-only, name, exposure, active-share and risk limits.
    R is a signal-retention budget, not a forecast of expected stock returns.
    Optional neutral_exposure columns impose exact zero active style exposures.
    Optional soft variance penalty is normalized by the existing annual risk budget.
    impact_cost, when supplied, prices exact |trade weight|**1.5 using power cones.
    """
    b, aim, now, h, beta, root, d, cost = map(
        lambda x: np.asarray(x, dtype=float),
        (benchmark, desired_active, current, industry, beta, factor_root, specific_variance, trade_cost))
    n = len(b)
    neutral = np.empty((n, 0)) if neutral_exposure is None else np.asarray(neutral_exposure, dtype=float)
    impact = None if impact_cost is None else np.asarray(impact_cost,dtype=float)
    if (b.ndim != 1 or not n or any(x.shape != (n,) for x in (aim, now, beta, d, cost))
            or h.ndim != 2 or h.shape[0] != n or root.ndim != 2 or root.shape[1] != n
            or not all(np.isfinite(x).all() for x in (b, aim, now, h, beta, root, d, cost))
            or (b <= 0).any() or abs(b.sum()-1) > 1e-8 or min(retention_bp, risk_cap) <= 0
            or neutral.ndim != 2 or neutral.shape[0] != n or not np.isfinite(neutral).all()
            or not np.isfinite(risk_penalty_bp) or risk_penalty_bp < 0
            or impact is not None and (impact.shape!=(n,) or not np.isfinite(impact).all() or (impact<0).any())
            or (d < 0).any() or (cost < 0).any() or (now < 0).any()):
        raise ValueError('Finite, dated portfolio and positive benchmark weights are required')
    denominator = np.sum(aim**2 / b)
    if denominator < 1e-16:
        return b.copy(), 'no_signal'
    # Variables are active weights, absolute trades, absolute active weights.
    eye = sparse.eye(n, format='csc')
    one = sparse.csc_matrix(np.ones((1, n)))

    def block(a, u=None, v=None):
        empty = sparse.csc_matrix((a.shape[0], n))
        return sparse.hstack([a, empty if u is None else u, empty if v is None else v], format='csc')

    upper = np.minimum(np.maximum(.01, b)-b, .005)
    lower = np.maximum(-b, -.005)
    exposure = sparse.csc_matrix(np.vstack([h.T, beta]))
    width = np.r_[np.repeat(.02, h.shape[1]), .05]
    limits = sparse.vstack([
        block(eye), block(-eye), block(exposure), block(-exposure),
        block(eye, -eye), block(-eye, -eye), block(eye, v=-eye), block(-eye, v=-eye),
        block(sparse.csc_matrix((1, n)), v=one),
    ], format='csc')
    x = now-b
    rhs = np.r_[upper, -lower, width, width, x, -x, np.zeros(2*n), .10]
    cone = sparse.vstack([
        block(sparse.csc_matrix((1, n))), block(-sparse.diags(np.sqrt(d))), block(-sparse.csc_matrix(root)),
    ], format='csc')
    equality = block(sparse.vstack([one, sparse.csc_matrix(neutral.T)], format='csc'))
    penalty = 2 * retention_bp / 1e4 / (denominator * b)
    quadratic = sparse.diags(np.r_[penalty, np.zeros(2*n)], format='csc')
    linear = np.r_[-penalty*aim, cost, np.zeros(n)]
    if risk_penalty_bp:
        # Introduce k factor-return variables instead of forming a dense n x n covariance.
        k = len(root)
        empty = lambda rows: sparse.csc_matrix((rows, k))
        extra = sparse.hstack([block(sparse.csc_matrix(root)), -sparse.eye(k)], format='csc')
        equality = sparse.vstack([sparse.hstack([equality, empty(equality.shape[0])]), extra], format='csc')
        limits = sparse.hstack([limits, empty(limits.shape[0])], format='csc')
        cone = sparse.hstack([cone, empty(cone.shape[0])], format='csc')
        coefficient = risk_penalty_bp / 1e4 * 252 / risk_cap**2
        quadratic = sparse.diags(np.r_[penalty+2*coefficient*d, np.zeros(2*n),
                                       np.full(k, 2*coefficient)], format='csc')
        linear = np.r_[linear, np.zeros(k)]
    matrix = sparse.vstack([equality, limits, cone], format='csc')
    rhs = np.r_[np.zeros(equality.shape[0]), rhs, risk_cap / np.sqrt(252), np.zeros(n+len(root))]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.max_iter = 150
    settings.tol_feas = 1e-9
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-8
    cones = [clarabel.ZeroConeT(equality.shape[0]), clarabel.NonnegativeConeT(limits.shape[0]),
             clarabel.SecondOrderConeT(1+n+len(root))]
    if impact is not None:
        # Explicit weight-unit scaling above already balances the power epigraph.
        # Automatic equilibration stalled on a dated 1000-name regression case.
        settings.equilibrate_enable=False
        previous_variables=matrix.shape[1]
        matrix=sparse.hstack([matrix,sparse.csc_matrix((matrix.shape[0],n))],format='csc')
        # Rescale the epigraph by s_i=b_i to keep cone coordinates in weight units:
        # (t_i, s_i, u_i) in PowerCone(2/3) => sqrt(s_i)*t_i >= u_i**(3/2).
        # This is an exact variable substitution, not an economic parameter change.
        rows=np.r_[3*np.arange(n),3*np.arange(n)+2]
        columns=np.r_[previous_variables+np.arange(n),n+np.arange(n)]
        power=sparse.csc_matrix((-np.ones(2*n),(rows,columns)),shape=(3*n,previous_variables+n))
        matrix=sparse.vstack([matrix,power],format='csc')
        power_rhs=np.zeros(3*n);power_rhs[1::3]=b
        rhs=np.r_[rhs,power_rhs]
        quadratic=sparse.block_diag([quadratic,sparse.csc_matrix((n,n))],format='csc')
        linear=np.r_[linear,impact*np.sqrt(b)]
        cones += [clarabel.PowerConeT(2/3) for _ in range(n)]
    result = clarabel.DefaultSolver(quadratic, 100*linear, matrix, 100*rhs, cones, settings).solve()
    numerical_retries=0
    if impact is not None:
        def certified(solution):
            return (str(solution.status) in {'Solved','AlmostSolved'}
                    and max(solution.r_prim,solution.r_dual)<=1e-7
                    and abs(solution.obj_val-solution.obj_val_dual)<=1e-6*(1+abs(solution.obj_val)))
        # Fixed numerical retries solve exactly the same matrices and objective.
        # They never inspect returns and never relax feasibility or gap tolerances.
        for equilibrate,step in [(False,.95),(True,.95),(False,.9)]:
            if certified(result):break
            settings.equilibrate_enable=equilibrate;settings.max_step_fraction=step
            result=clarabel.DefaultSolver(quadratic,100*linear,matrix,100*rhs,cones,settings).solve()
            numerical_retries+=1
        if not certified(result):
            raise RuntimeError(f'Exact impact optimization lacks a numerical certificate: {result.status}')
    if str(result.status) not in {'Solved', 'AlmostSolved'}:
        raise RuntimeError(f'Cost projection failed: {result.status}')
    a = np.asarray(result.x[:n]) / 100
    predicted = np.sqrt(252*(np.square(root @ a).sum() + d @ a**2))
    if (abs(a.sum()) > 1e-7 or (a < lower-1e-7).any() or (a > upper+1e-7).any()
            or (np.abs(exposure @ a) > width+1e-7).any() or np.abs(a).sum() > .10+1e-7
            or predicted > risk_cap+1e-7 or (np.abs(neutral.T @ a) > 1e-7).any()):
        raise RuntimeError('Cost projection violates the portfolio contract')
    w = np.maximum(b+a, 0)
    status=str(result.status)+(f'_power_retry_{numerical_retries}' if numerical_retries else '')
    return w/w.sum(), status


def paired_metrics(daily, control, *, start, end, label):
    """Active Sharpe = annual arithmetic excess / annualized daily excess volatility."""
    part = daily.loc[daily.trade_date.between(start, end)]
    wide = part.pivot(index='trade_date', columns='strategy', values='net_return')
    if wide.empty or wide.isna().any(axis=None) or control not in wide:
        raise ValueError('Every arm must have exactly the same finite return calendar')
    if not np.isfinite(wide).all(axis=None) or (wide <= -1).any(axis=None):
        raise ValueError('Invalid portfolio returns')
    rng = np.random.default_rng(852)
    n, block = len(wide), 20
    starts = rng.integers(n, size=(2000, (n+block-1)//block))
    bootstrap = (starts[:, :, None] + np.arange(block)).reshape(2000, -1)[:, :n] % n
    out = []
    for name in wide:
        r, base = wide[name].to_numpy(), wide[control].to_numpy()
        excess = r-base
        logs = np.log1p(r)-np.log1p(base)
        nav = np.r_[1., np.cumprod(1+r)]
        max_dd = -np.min(nav/np.maximum.accumulate(nav)-1)
        annual = np.expm1(252*np.log1p(r).mean())
        volatility = r.std(ddof=1)*np.sqrt(252)
        te = excess.std(ddof=1)*np.sqrt(252)
        rows = part.loc[part.strategy.eq(name)]
        worst_five = logs.copy()
        worst_five[np.argsort(logs)[-min(5, n):]] = 0
        draws = logs[bootstrap].mean(axis=1)
        lo, hi = np.expm1(252*np.quantile(draws, [.025, .975]))
        p = (1+(np.abs(draws-logs.mean()) >= abs(logs.mean())).sum()) / (1+len(draws))
        out.append(dict(window=label, strategy=name, reference=control, first=wide.index[0], last=wide.index[-1],
                        days=n, annual_return=annual, annual_volatility=volatility,
                        sharpe_rf0=252*r.mean()/volatility if volatility else np.nan,
                        max_drawdown=max_dd, calmar=annual/max_dd if max_dd else np.nan,
                        geometric_net_excess=np.expm1(252*logs.mean()), tracking_error=te,
                        active_sharpe=252*excess.mean()/te if te else np.nan,
                        net_excess_ci_low=lo, net_excess_ci_high=hi, p_two_sided=p,
                        top_five_zeroed_excess=np.expm1(252*worst_five.mean()),
                        annual_one_way_turnover=252*rows.turnover_one_way.mean(),
                        annual_cost_fraction=252*rows.cost_fraction.mean()))
    result = pd.DataFrame(out)
    pvals = result.loc[~result.strategy.eq(control), 'p_two_sided'].sort_values()
    adjusted = np.minimum(1, np.maximum.accumulate(pvals.to_numpy()*(len(pvals)-np.arange(len(pvals)))))
    result.loc[pvals.index, 'holm_p_within_this_experiment'] = adjusted
    return result
