"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd

BLOCKS, DRAWS, SEED = (20, 60), 2000, 852


def drawdown(gross):
    nav = np.r_[1.0, np.cumprod(gross)]
    return float(np.min(nav / np.maximum.accumulate(nav) - 1))


def metrics(s, b):
    a = s.net_return.to_numpy() - b.net_return.to_numpy()
    gs, gb = 1 + s.net_return.to_numpy(), 1 + b.net_return.to_numpy()
    logrel = np.log(gs) - np.log(gb)
    te = np.std(a, ddof=1) * np.sqrt(252)
    sd = s.net_return.std(ddof=1) * np.sqrt(252)
    top = np.argsort(-logrel, kind="stable")[: min(5, len(a))]
    stress = logrel.copy()
    stress[top] = 0
    total_annual = float(np.expm1(252 * np.mean(np.log(gs))))
    relative_annual = float(np.expm1(252 * np.mean(logrel)))
    total_dd, relative_dd = drawdown(gs), drawdown(gs / gb)
    return dict(
        days=len(a),
        first=str(s.trade_date.iat[0]),
        last=str(s.trade_date.iat[-1]),
        active_ir=float(252 * np.mean(a) / te),
        realized_annual_te=float(te),
        annual_arithmetic_active=float(252 * np.mean(a)),
        geometric_net_active=relative_annual,
        cumulative_relative=float(np.expm1(np.sum(logrel))),
        annual_total_return=total_annual,
        annual_passive_return=float(np.expm1(252 * np.mean(np.log(gb)))),
        total_sharpe_zero_rf=float(252 * s.net_return.mean() / sd),
        annual_total_vol=float(sd),
        absolute_max_drawdown=total_dd,
        passive_max_drawdown=drawdown(gb),
        relative_max_drawdown=relative_dd,
        total_calmar=total_annual / abs(total_dd) if total_dd < 0 else None,
        relative_calmar=relative_annual / abs(relative_dd) if relative_dd < 0 else None,
        strategy_fees_cny=float(s.fees_cny.sum()),
        passive_fees_cny=float(b.fees_cny.sum()),
        annual_strategy_cost_fraction=float(252 * s.cost_fraction.mean()),
        annual_passive_cost_fraction=float(252 * b.cost_fraction.mean()),
        annual_oneway_turnover=float(252 * s.turnover_one_way.mean()),
        passive_annual_oneway_turnover=float(252 * b.turnover_one_way.mean()),
        top5_log_relative_neutralized_geometric_net_active=float(
            np.expm1(252 * np.mean(stress))
        ),
        top5_log_relative_contribution=float(logrel[top].sum()),
        top5_days=[str(s.trade_date.iat[i]) for i in top],
        start_nav_cny=float(s.nav.iat[0] / gs[0]),
        end_nav_cny=float(s.nav.iat[-1]),
        passive_start_nav_cny=float(b.nav.iat[0] / gb[0]),
        passive_end_nav_cny=float(b.nav.iat[-1]),
    )


def bootstrap(s, b, block, draws=DRAWS, seed=SEED):
    """Paired circular blocks; centered log-relative null, descriptive percentile CIs."""
    rng = np.random.default_rng(seed)
    x, y = s.net_return.to_numpy(), b.net_return.to_numpy()
    n = len(x)
    starts = rng.integers(0, n, size=(draws, (n + block - 1) // block))
    ix = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    a = (x - y)[ix]
    z = np.log1p(x) - np.log1p(y)
    zb = z[ix]
    geom = np.expm1(252 * zb.mean(axis=1))
    ir = np.sqrt(252) * a.mean(axis=1) / a.std(axis=1, ddof=1)
    # Center BEFORE block sampling, retaining serial structure and pairing.
    null = (z - z.mean())[ix].mean(axis=1)
    p = (1 + np.count_nonzero(null >= z.mean())) / (draws + 1)
    return dict(
        block=block,
        draws=draws,
        seed=seed,
        geometric_net_active_ci95=[float(v) for v in np.quantile(geom, [0.025, 0.975])],
        active_ir_ci95=[float(v) for v in np.quantile(ir, [0.025, 0.975])],
        net_positive_centered_one_sided_p=float(p),
        interpretation="Descriptive circular-block inference after development selection and known legacy test exposure; not pristine holdout significance",
    )


def holm(values):
    p = np.asarray(values, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(
        1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    )
    out = np.empty(len(p))
    out[order] = adjusted
    return out.tolist()
