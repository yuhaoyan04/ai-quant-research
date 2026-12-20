"""Fee-only research account: ideal fills, proportional adjusted-price returns.

State annotations remain data. No ADV, spread, impact, price-limit or halt gate is
used here. A missing mark must be supplied explicitly by the valuation layer.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import clarabel
from scipy import sparse as sp
from .execution import CostModel, public_rates


def liquidate_ended(target, holding, cash, overnight, ended):
    """Never reacquire a terminated instrument through a stale frozen target."""
    ended = np.asarray(ended, bool)
    if not ended.any() or (
        np.asarray(holding)[ended].sum() <= 1e-5
        and (target is None or np.asarray(target)[ended].sum() <= 1e-12)
    ):
        return target
    if target is None:
        opening = np.asarray(holding) * overnight
        target = opening / (opening.sum() + cash)
    target = np.asarray(target).copy()
    target[ended] = 0.0
    return target


def fee_rates(day, commission_bp=3.0):
    """Historical published fees plus an explicit constant broker-commission assumption."""
    duty, transfer = public_rates(day)
    model = CostModel(
        commission_bp=commission_bp,
        half_spread_bp=0,
        impact_coefficient=0,
        add_exchange_fees=True,
    )
    buy = (model.effective_commission_bp(day) + float(transfer)) / 1e4
    return buy, buy + float(duty) / 1e4


def fill_fee_only(holding, cash, weights, day, commission_bp=3.0):
    """Solve post-cost NAV exactly; all requested positions fill at the supplied mark."""
    holding = np.asarray(holding, float)
    w = np.asarray(weights, float)
    if (
        holding.ndim != 1
        or holding.shape != w.shape
        or not np.isfinite(np.r_[holding, w, cash]).all()
    ):
        raise ValueError("Aligned finite account and weights required")
    if cash < 0 or (holding < 0).any() or (w < 0).any() or w.sum() > 1 + 1e-10:
        raise ValueError("Long-only funded weights required")
    if w.sum() > 1:
        w = w / w.sum()
    nav = float(holding.sum() + cash)
    if nav <= 0:
        raise ValueError("Nonpositive NAV")
    buy_rate, sell_rate = fee_rates(day, commission_bp)

    def orders(value):
        delta = w * value - holding
        buys = np.maximum(delta, 0)
        sells = np.maximum(-delta, 0)
        fees = buy_rate * buys + sell_rate * sells
        return buys, sells, fees

    lo, hi = 0.0, nav
    for _ in range(64):
        mid = (lo + hi) / 2
        fees = orders(mid)[2].sum()
        if mid + fees > nav:
            hi = mid
        else:
            lo = mid
    post = (lo + hi) / 2
    buys, sells, fees = orders(post)
    new_holding = w * post
    new_cash = float(cash + sells.sum() - buys.sum() - fees.sum())
    if new_cash < -1e-6:
        raise ArithmeticError("Cash reconciliation failed")
    return new_holding, max(0.0, new_cash), buys, sells, fees


@dataclass
class ResearchAccount:
    name: str
    holdings: np.ndarray
    cash: float

    def step(
        self, day, overnight, intraday, weights=None, commission_bp=3.0, carried=None
    ):
        overnight = np.asarray(overnight, float)
        intraday = np.asarray(intraday, float)
        if (
            overnight.shape != self.holdings.shape
            or intraday.shape != self.holdings.shape
            or not np.isfinite(np.r_[overnight, intraday]).all()
            or (overnight <= 0).any()
            or (intraday <= 0).any()
        ):
            raise ValueError("Positive supplied valuation factors required")
        previous = float(self.holdings.sum() + self.cash)
        start = self.holdings.copy()
        holding = start * overnight
        opening = float(holding.sum())
        prior_cash = self.cash
        buy = sell = fees = 0.0
        if weights is not None:
            holding, self.cash, buys, sells, charges = fill_fee_only(
                holding, self.cash, weights, day, commission_bp
            )
            buy = float(buys.sum())
            sell = float(sells.sum())
            fees = float(charges.sum())
        post = float(holding.sum())
        self.holdings = holding * intraday
        nav = float(self.holdings.sum() + self.cash)
        return dict(
            trade_date=str(day),
            strategy=self.name,
            nav=nav,
            net_return=nav / previous - 1,
            prior_stock_cny=float(start.sum()),
            prior_cash_cny=float(prior_cash),
            opening_stock_cny=opening,
            buy_cny=buy,
            sell_cny=sell,
            fees_cny=fees,
            post_trade_stock_cny=post,
            post_trade_cash_cny=float(self.cash),
            close_stock_cny=float(self.holdings.sum()),
            overnight_pnl_cny=opening - float(start.sum()),
            intraday_pnl_cny=float(self.holdings.sum()) - post,
            turnover_one_way=(buy + sell) / (2 * previous),
            cost_fraction=fees / previous,
            cash_weight=float(self.cash / nav),
            carried_mark_weight=(
                float(start[np.asarray(carried, bool)].sum() / previous)
                if carried is not None
                else 0.0
            ),
        )


def solve_research(
    b,
    current,
    alpha,
    h,
    beta,
    root,
    d,
    day,
    *,
    risk_cap=0.0064,
    share=0.04,
    name=0.004,
    industry_limit=0.016,
    beta_limit=0.04,
    turnover=0.15,
    penalty=25.0,
    commission_bp=3.0,
):
    """Convex alpha/risk/linear-fee objective, without liquidity or execution constraints."""
    b, current, alpha, beta, d = (
        np.asarray(x, float) for x in (b, current, alpha, beta, d)
    )
    h = np.asarray(h, float)
    root = np.asarray(root, float)
    n = len(b)
    k = len(root)
    total = 3 * n + k
    if (
        not all(np.isfinite(x).all() for x in [b, current, alpha, h, beta, root, d])
        or abs(b.sum() - 1) > 1e-8
        or (b < 0).any()
        or (d < 0).any()
        or (current < 0).any()
        or current.sum() > 1 + 1e-8
    ):
        raise ValueError("Invalid complete account/risk inputs")
    if root.shape != (k, n) or h.shape[0] != n:
        raise ValueError("Risk dimensions differ")

    def block(a=None, u=None, v=None, z=None, rows=None):
        values = [a, u, v, z]
        sizes = [n, n, n, k]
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

    eye = sp.eye(n, format="csc")
    one = sp.csc_matrix(np.ones((1, n)))
    x = current - b
    upper = np.minimum(np.maximum(0.01, b) - b, name)
    lower = np.maximum(-b, -name)
    # An exited basket name has target zero; all such orders are ideal research fills.
    upper[b == 0] = 0.0
    lower[b == 0] = 0.0
    expo = np.vstack([h.T, beta])
    width = np.r_[np.full(h.shape[1], industry_limit), beta_limit]
    limits = [
        block(a=eye),
        block(a=-eye),
        block(a=eye, u=-eye),
        block(a=-eye, u=-eye),
        block(a=eye, v=-eye),
        block(a=-eye, v=-eye),
        block(a=expo),
        block(a=-expo),
        block(a=one),
        block(a=-one),
        block(a=-one, v=one),
    ]
    rhs = [
        upper,
        -lower,
        x,
        -x,
        np.zeros(n),
        np.zeros(n),
        width,
        width,
        np.array([0.0]),
        np.array([0.005]),
        np.array([2 * share]),
    ]
    limit = 1.0 if current.sum() < 1e-8 else turnover
    if limit is not None:
        limits.append(block(u=one))
        rhs.append(np.array([2 * limit]))
    limit_matrix = sp.vstack(limits, format="csc")
    limit_rhs = np.concatenate(rhs)
    equality = block(a=-root, z=sp.eye(k))
    risk = sp.vstack(
        [block(rows=1), block(a=-sp.diags(np.sqrt(d))), block(z=-sp.eye(k))],
        format="csc",
    )
    matrix = sp.vstack([equality, limit_matrix, risk], format="csc")
    bound = (
        np.r_[np.zeros(k), limit_rhs, risk_cap / np.sqrt(252), np.zeros(n + k)] * 100
    )
    buy, sell = fee_rates(day, commission_bp)
    P = sp.diags(
        np.r_[2 * penalty * d, np.zeros(2 * n), np.full(k, 2 * penalty)], format="csc"
    )
    q = (
        np.r_[-alpha + (buy - sell) / 2, np.full(n, (buy + sell) / 2), np.zeros(n + k)]
        * 100
    )
    cones = [
        clarabel.ZeroConeT(k),
        clarabel.NonnegativeConeT(limit_matrix.shape[0]),
        clarabel.SecondOrderConeT(1 + n + k),
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.max_iter = 160
    settings.tol_feas = 1e-8
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-7
    result = clarabel.DefaultSolver(P, q, matrix, bound, cones, settings).solve()
    proof = dict(
        status=str(result.status),
        primal_residual=float(result.r_prim),
        dual_residual=float(result.r_dual),
        economic_gap=float(abs(result.obj_val - result.obj_val_dual) / 1e4),
        execution_model="ideal_fee_only",
    )
    if (
        str(result.status) not in ["Solved", "AlmostSolved"]
        or max(result.r_prim, result.r_dual) > 1e-7
        or proof["economic_gap"] > 1e-8
    ):
        return None, proof
    w = b + np.asarray(result.x[:n]) / 100
    w[np.abs(w) < 1e-10] = 0
    a = w - b
    cash = 1 - w.sum()
    te = float(np.sqrt(252 * (np.square(root @ a).sum() + d @ a**2)))
    tr = np.abs(w - current).sum() / 2
    if (
        min(w) < -1e-7
        or cash < -1e-7
        or cash > 0.005 + 1e-7
        or te > risk_cap + 1e-6
        or (np.abs(a).sum() + cash) / 2 > share + 1e-6
    ):
        return None, {**proof, "status": "financial_recheck_failed"}
    if (
        (a > upper + 1e-7).any()
        or (a < lower - 1e-7).any()
        or (np.abs(expo @ a) > width + 1e-7).any()
        or (limit is not None and tr > limit + 1e-7)
    ):
        return None, {**proof, "status": "position_recheck_failed"}
    w = np.maximum(w, 0)
    if w.sum() > 1:
        w /= w.sum()
    return w, {
        **proof,
        "forecast_te": te,
        "turnover": float(tr),
        "cash": float(1 - w.sum()),
    }
