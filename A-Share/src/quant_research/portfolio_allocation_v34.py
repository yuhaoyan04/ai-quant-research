"""Translate frozen forecasts and actual holdings into a causal QP intent."""

from collections import Counter
import numpy as np
from quant_research.portfolio_cash_qp import solve_cash_allocation


def allocation(
    book,
    refresh,
    account,
    names,
    today,
    nav,
    budget,
    history,
    signal,
    scores,
    policy,
    liquidity_history,
    risk_inputs,
    market_views,
    reference,
    closed=frozenset(),
):
    from quant_research.intraday_backtest import dec

    if getattr(policy, "stock_budget", None) is not None:
        raise ValueError("A fixed stock budget requires the validated invested allocation adapter")
    if not names or budget <= 0:
        return (), {"qp_status": "empty", "qp_fallback": False, "qp_exposure": 0.0}
    sleeve = book.sleeves[refresh]
    passive = Counter()
    for i, other in enumerate(book.sleeves):
        if i != refresh:
            passive.update(other.positions)
    for sid, qty in sleeve.positions.items():
        if sid not in names:
            passive[sid] += qty
    passive = {sid: qty for sid, qty in passive.items() if sid not in closed}
    universe = list(dict.fromkeys([*names, *passive]))
    n = len(names)
    est = risk_inputs.at(signal, universe)
    if est["source_date"] > np.datetime64(signal):
        raise ValueError("Future covariance estimate")

    def value(sid, qty):
        quote = reference(today.get(sid))
        price = quote[0] if quote else account.prices.get(sid, 0)
        return float(qty * price)

    old = np.array(
        [value(sid, sleeve.positions.get(sid, 0)) / float(budget) for sid in names]
    )
    p = np.array([value(sid, passive.get(sid, 0)) / float(nav) for sid in universe])
    beta = est["beta"]
    var = 5 * est["market_variance"]
    residual = 5 * est["residual"]
    cov = var * np.outer(beta[:n], beta[:n]) + np.diag(residual[:n])
    passive_gradient = var * beta[:n] * (beta @ p) + residual[:n] * p[:n]
    pure = scores.select(names, "raw", 1.0)
    joint = policy.weighting == "joint_cash_qp"
    if joint and signal not in market_views:
        raise ValueError("Missing pretrade market-return forecast")
    market = (
        policy.qp_market_shrinkage * np.clip(market_views[signal], -0.02, 0.02)
        if joint
        else 0.0
    )
    mu = policy.qp_alpha_shrinkage * np.clip(pure, -0.05, 0.05) + beta[:n] * market
    window = liquidity_history.amounts(signal, names)
    fallback = window <= 0
    window = np.where(fallback, 0.01 * est["adv"][:n], window)
    capacity = window * 0.05 / float(budget)
    capacity = np.maximum(capacity, 0)
    minimum = 15.0 / 10000
    B = []
    S = []
    for i, sid in enumerate(names):
        quote = reference(today.get(sid))
        price = float(quote[0])
        code = today[sid].instrument_id
        size = max(float(budget) / n, price * 100)
        spread = max(0.0002, 0.005 / price)
        impact = (
            (2 / 3) * 0.5 * est["sigma"][i] * np.sqrt(size / max(est["adv"][i], 1.0))
        )
        B.append(
            float(
                account.settings.fees.quote(account.day, code, "buy", dec(size)).total
            )
            / size
            + spread
            + impact
            + policy.optimizer_turnover_bps / 10000
        )
        S.append(
            float(
                account.settings.fees.quote(account.day, code, "sell", dec(size)).total
            )
            / size
            + spread
            + impact
            + policy.optimizer_turnover_bps / 10000
        )
    name_limit = np.full(n, 2 / n)
    if joint:
        name_limit = np.minimum(
            name_limit, np.maximum(0.02 - p[:n], 0) * float(nav / budget)
        )
    cash = (
        None
        if not joint
        else max(0, min(float(sleeve.cash), float(account.cash)) - 5 * n)
        / (1.012 * float(budget))
    )
    result = solve_cash_allocation(
        mu,
        cov,
        passive_gradient,
        old,
        risk_aversion=policy.optimizer_risk_aversion,
        sleeve_fraction=float(budget / nav),
        buy_cost=B,
        sell_cost=S,
        capacity=capacity,
        buying_cash=cash,
        fully_invested=not joint,
        name_limit=name_limit,
    )
    audit = dict(
        qp_status=result.status,
        qp_fallback=result.fallback,
        qp_primal_residual=result.primal_residual,
        qp_dual_residual=result.dual_residual,
        qp_iterations=result.iterations,
        qp_retries=result.retries,
        qp_exposure=float(result.weights.sum()),
        qp_intended_buy_fraction=float(np.maximum(result.weights - old, 0).sum()),
        qp_available_buy_fraction=cash,
        qp_forecast_capacity_fallbacks=int(fallback.sum()),
        qp_risk_source_date=str(est["source_date"]),
        qp_market_mean=market,
    )
    return tuple(dec(w) for w in result.weights), audit
