"""Invest the attainable stock budget first; optimize alpha/risk/turnover second."""

from collections import Counter
from functools import partial
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest
from quant_research.intraday_backtest import dec
from quant_research.portfolio_allocation_v34 import allocation as cash_allocation


def capacity_members(
    eligible,
    sleeve,
    policy,
    book,
    refresh,
    budget,
    account,
    today,
    signal,
    liquidity,
    reference,
    *,
    nav=None,
):
    """Finance equal slots from held value and lagged window capacity, then rank.

    Grow the basket when investment needs it; shrink at most one size step.
    This never reads the execution day's realized volume for member selection.
    """
    from quant_research.close1d_allocation import retain_ranked

    if not eligible or budget <= 0:
        return policy.top_k, [], 0.0
    expected = liquidity.amounts(signal, eligible) * 0.05
    resources = {}
    shared = frozenset(
        sid for i, s in enumerate(book.sleeves) if i != refresh for sid in s.positions
    )
    passive = Counter()
    for i, other in enumerate(book.sleeves):
        if i != refresh:
            passive.update(other.positions)
    for sid, amount in zip(eligible, expected):
        quote = reference(today.get(sid))
        held = sleeve.positions.get(sid, 0)
        own = float(held * (quote[0] if quote else account.prices.get(sid, 0)))
        resource = own + (float(amount) if quote else 0.0)
        if nav is not None:
            price = quote[0] if quote else account.prices.get(sid, 0)
            room = max(0, 0.02 * float(nav) - float(passive.get(sid, 0) * price))
            resource = min(resource, room)
        resources[sid] = resource
    sizes = list(
        range(policy.adaptive_min or policy.top_k, policy.top_k, policy.adaptive_step)
    ) + [policy.top_k]
    goal = float(budget) * policy.stock_budget
    options = []
    for size in sizes:
        liquid = [sid for sid in eligible if resources[sid] >= goal / size - 1e-6]
        chosen = retain_ranked(
            liquid,
            sleeve.positions,
            size,
            shared_holdings=shared,
            rank_bonus=policy.overlap_rank_bonus,
        )
        coverage = sum(min(goal / size, resources[sid]) for sid in chosen) / goal
        options.append((size, chosen, coverage))
    passing = [
        i
        for i, (size, names, cov) in enumerate(options)
        if len(names) >= size and cov >= 1 - 1e-8
    ]
    if passing:
        take = passing[0]
        if sleeve.last_target_size is not None:
            minimum = max(sizes[0], sleeve.last_target_size - policy.adaptive_step)
            allowed = [i for i in passing if options[i][0] >= minimum]
            take = allowed[0] if allowed else passing[-1]
        return options[take]
    rank = {sid: i for i, sid in enumerate(eligible)}
    most = set(
        sorted(eligible, key=lambda sid: (-resources[sid], rank[sid]))[: policy.top_k]
    )
    chosen = [sid for sid in eligible if sid in most]
    coverage = (
        sum(min(goal / max(1, len(chosen)), resources[sid]) for sid in chosen) / goal
    )
    return policy.top_k, chosen, coverage


def solve_invested(
    mu,
    cov,
    gradient,
    old,
    buy_cap,
    sell_cap,
    name_cap,
    cash,
    target,
    buy_cost,
    sell_cost,
    *,
    reuse_sales,
    gamma=4.0,
    fraction=0.2,
    buy_cash_factor=1.001,
    sell_cash_factor=0.999,
):
    """The maximum feasible investment is not traded against a soft turnover cost.

    b/s are nonnegative value changes, w=old+b-s. Forecast buying power uses
    explicit expected fee/slippage buffers; actual proceeds follow actual fills.
    A constructive feasible fallback preserves every constraint.
    """
    import osqp

    mu, g, old, bc, sc, limit = [
        np.asarray(v, float) for v in [mu, gradient, old, buy_cap, sell_cap, name_cap]
    ]
    cov = np.asarray(cov, float)
    n = len(mu)
    if (
        not n
        or any(v.shape != (n,) for v in [g, old, bc, sc, limit])
        or cov.shape != (n, n)
    ):
        raise ValueError("Aligned nonempty invested inputs required")
    if (
        not all(np.isfinite(v).all() for v in [mu, g, old, bc, sc, limit, cov])
        or min(old.min(), bc.min(), sc.min(), limit.min(), cash, target) < 0
        or target > 1
        or old.sum() > 1 + 1e-7
    ):
        raise ValueError("Invalid invested cash/capacity")
    lo = np.maximum(0, old - sc)
    hi = np.maximum(lo, np.minimum(limit, old + bc))
    base = np.clip(old, lo, hi)
    if not (
        np.isfinite(
            [cash, target, gamma, fraction, buy_cash_factor, sell_cash_factor]
        ).all()
        and gamma > 0
        and 0 < fraction <= 1
        and buy_cash_factor >= 1
        and 0 <= sell_cash_factor <= 1
    ):
        raise ValueError("Invalid investment risk/cash coefficients")
    buy_factor, sell_factor = buy_cash_factor, (
        sell_cash_factor if reuse_sales else 0.0
    )
    forced_sales = np.maximum(old - base, 0).sum()
    available = cash + sell_factor * forced_sales
    maximum = base.sum() + min(
        np.maximum(hi - base, 0).sum(), max(0, available) / buy_factor
    )
    desired = max(lo.sum(), min(target, maximum))
    start = base.copy()
    if desired >= base.sum():
        room = hi - base
        if room.sum() > 0:
            start += room * ((desired - base.sum()) / room.sum())
    else:
        room = base - lo
        if room.sum() > 0:
            start -= room * ((base.sum() - desired) / room.sum())
    B, S = [np.broadcast_to(np.asarray(v, float), (n,)) for v in [buy_cost, sell_cost]]
    if not np.isfinite(B + S).all() or min(B.min(), S.min()) < 0:
        raise ValueError("Invalid expected costs")
    diagonal = 2 * 0.001 / np.maximum(bc, 0.002)
    h = gamma * fraction * (cov + cov.T) / 2 + np.eye(n) * 1e-10
    quadratic = (
        sparse.block_diag(
            [sparse.csc_matrix(h), sparse.diags(diagonal), sparse.diags(diagonal)],
            format="csc",
        )
        * 10000
    )
    q = np.r_[gamma * g - mu, B, S] * 10000
    eye = sparse.eye(n, format="csc")
    a = sparse.vstack(
        [
            sparse.hstack([eye, -eye, eye]),
            sparse.eye(3 * n),
            sparse.csc_matrix(np.r_[np.ones(n), np.zeros(2 * n)][None, :]),
            sparse.csc_matrix(
                np.r_[np.zeros(n), np.full(n, buy_factor), np.full(n, -sell_factor)][
                    None, :
                ]
            ),
        ],
        format="csc",
    )
    lower = np.r_[old, lo, np.zeros(2 * n), desired, -np.inf]
    upper = np.r_[old, hi, bc, np.minimum(sc, old), desired, cash]
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.triu(quadratic).tocsc(),
        q=q,
        A=a,
        l=lower,
        u=upper,
        verbose=False,
        eps_abs=1e-7,
        eps_rel=1e-7,
        max_iter=5000,
        polishing=True,
        adaptive_rho=True,
    )
    solver.warm_start(
        x=np.r_[start, np.maximum(start - old, 0), np.maximum(old - start, 0)]
    )
    r = solver.solve(raise_error=False)
    retries = 0
    if r.info.status_val not in [1, 2] or r.info.prim_res > 1e-6:
        solver.update_settings(max_iter=20000, eps_abs=5e-7, eps_rel=5e-7)
        r = solver.solve(raise_error=False)
        retries = 1
    w = r.x[:n] if r.x is not None else start

    def feasible(v):
        return (
            np.isfinite(v).all()
            and (v >= lo - 2e-6).all()
            and (v <= hi + 2e-6).all()
            and abs(v.sum() - desired) < 2e-6
            and (np.maximum(v - old, 0) <= bc + 2e-6).all()
            and (np.maximum(old - v, 0) <= sc + 2e-6).all()
            and buy_factor * np.maximum(v - old, 0).sum()
            - sell_factor * np.maximum(old - v, 0).sum()
            <= cash + 2e-6
        )

    fallback = r.info.status_val not in [1, 2] or not feasible(w)
    if fallback:
        w = start
    if not feasible(w):
        raise ValueError("Constructed investment fallback infeasible")
    w = np.maximum(w, 0)
    return w, dict(
        qp_status=r.info.status,
        qp_fallback=bool(fallback),
        qp_primal_residual=float(r.info.prim_res),
        qp_dual_residual=float(r.info.dual_res),
        qp_iterations=int(r.info.iter),
        qp_retries=retries,
        qp_desired_stock_budget=float(target),
        qp_attainable_stock_budget=float(desired),
        qp_budget_shortfall=float(max(0, target - desired)),
        qp_unavoidable_stock_excess=float(max(0, desired - target)),
        qp_buy_cash_factor=buy_factor,
        qp_sell_cash_factor=sell_factor,
    )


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
    *,
    profile,
    certificates,
):
    if profile["mode"] == "cash_reference":
        return cash_allocation(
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
            closed,
        )
    if policy.stock_budget != 0.99 or policy.exposure_mode is not None:
        raise ValueError(
            "Invested policy must fix its budget and disable gross market timing"
        )
    if not names or budget <= 0:
        return (), dict(
            qp_status="no_eligible_long_candidates",
            qp_fallback=False,
            qp_exposure=0.0,
            qp_cash_reason="no_eligible_long_candidates",
        )
    cert = certificates[int(signal.year)]
    if (
        not np.datetime64(cert["last_label_known"])
        < np.datetime64(cert["cutoff"])
        <= np.datetime64(signal)
    ):
        raise ValueError("Unmatured long-signal certificate")
    supported = bool(cert["curve"][-1] > 0 and np.ptp(scores.scores[:, 0]) > 1e-12)
    sleeve = book.sleeves[refresh]

    def value(sid, qty):
        quote = reference(today.get(sid))
        return float(qty * (quote[0] if quote else account.prices.get(sid, 0)))

    outside = [
        sid for sid in sleeve.positions if sid not in names and sid not in closed
    ]
    all_names = list(
        dict.fromkeys(
            [
                *names,
                *outside,
                *[
                    sid
                    for s in book.sleeves
                    for sid in s.positions
                    if sid not in closed
                ],
            ]
        )
    )
    estimate = risk_inputs.at(signal, all_names)
    if estimate["source_date"] > np.datetime64(signal):
        raise ValueError("Future invested risk estimate")
    window = liquidity_history.amounts(signal, all_names)
    window = np.where(window > 0, window, 0.01 * estimate["adv"])
    capacity = np.maximum(0, 0.05 * window) * policy.intent_horizon_sessions
    ix = {sid: i for i, sid in enumerate(all_names)}
    remaining = {}
    exit_proceeds = 0.0
    for sid in outside:
        old = value(sid, sleeve.positions[sid])
        quote = reference(today.get(sid))
        sellable = (
            value(sid, min(sleeve.positions[sid], account.available.get(sid, 0)))
            if quote
            else 0.0
        )
        sale = min(old, capacity[ix[sid]], sellable)
        remaining[sid] = old - sale
        exit_proceeds += sale * 0.99
    passive = Counter()
    for i, s in enumerate(book.sleeves):
        if i != refresh:
            passive.update(s.positions)
    p = np.array([value(sid, passive.get(sid, 0)) / float(nav) for sid in all_names])
    for sid, v in remaining.items():
        p[ix[sid]] += v / float(nav)
    n = len(names)
    old = np.array(
        [value(sid, sleeve.positions.get(sid, 0)) / float(budget) for sid in names]
    )
    bc = capacity[:n] / float(budget)
    sc = np.array(
        [
            min(
                capacity[j],
                value(
                    sid,
                    min(sleeve.positions.get(sid, 0), account.available.get(sid, 0)),
                ),
            )
            / float(budget)
            for j, sid in enumerate(names)
        ]
    )
    if not supported:
        bc[:] = 0
    beta = estimate["beta"]
    var = 5 * estimate["market_variance"]
    res = 5 * estimate["residual"]
    cov = var * np.outer(beta[:n], beta[:n]) + np.diag(res[:n])
    gradient = var * beta[:n] * (beta @ p) + res[:n] * p[:n]
    center = float(np.median(scores.scores[:, 0]))
    mu = policy.qp_alpha_shrinkage * np.clip(
        scores.select(names, "raw", 1.0) - center, -0.05, 0.05
    )
    buy_cost = []
    sell_cost = []
    for j, sid in enumerate(names):
        quote = reference(today.get(sid))
        price = float(quote[0])
        code = today[sid].instrument_id
        size = max(float(budget) / n, 100 * price)
        spread = max(0.0002, 0.005 / price)
        impact = (
            (2 / 3)
            * 0.5
            * estimate["sigma"][j]
            * np.sqrt(size / max(estimate["adv"][j], 1.0))
        )
        for side, target in [("buy", buy_cost), ("sell", sell_cost)]:
            target.append(
                float(
                    account.settings.fees.quote(
                        account.day, code, side, dec(size)
                    ).total
                )
                / size
                + spread
                + impact
                + policy.optimizer_turnover_bps / 10000
            )
    limit = np.minimum(2 / n, np.maximum(0.02 - p[:n], 0) * float(nav / budget))
    reuse = policy.execution_cash_mode == "sell_first"
    cash = max(0, min(float(sleeve.cash), float(account.cash)) - 5 * n)
    if reuse:
        cash += exit_proceeds
    target = max(
        0, 1 - profile["cash_reserve"] - sum(remaining.values()) / float(budget)
    )
    w, audit = solve_invested(
        mu,
        cov,
        gradient,
        old,
        bc,
        sc,
        limit,
        cash / float(budget),
        target,
        buy_cost,
        sell_cost,
        reuse_sales=reuse,
        gamma=policy.optimizer_risk_aversion,
        fraction=float(budget / nav),
        buy_cash_factor=1
        + max(np.asarray(buy_cost) - policy.optimizer_turnover_bps / 10000),
        sell_cash_factor=max(
            0, 1 - max(np.asarray(sell_cost) - policy.optimizer_turnover_bps / 10000)
        ),
    )
    audit.update(
        qp_exposure=float(w.sum()),
        qp_intended_buy_fraction=float(np.maximum(w - old, 0).sum()),
        qp_intended_sell_fraction=float(np.maximum(old - w, 0).sum()),
        qp_available_buy_fraction=float(cash / float(budget)),
        qp_risk_source_date=str(estimate["source_date"]),
        qp_market_mean=0.0,
        qp_signal_supported=supported,
        qp_signal_center=center,
        qp_forecast_sale_proceeds=float(exit_proceeds if reuse else 0),
        qp_outside_unavoidable_fraction=float(sum(remaining.values()) / float(budget)),
        qp_cash_reason=(
            "no_differential_train_supported_long_signal"
            if not supported
            else (
                "forecast_cash_capacity_or_name_limit"
                if audit["qp_budget_shortfall"] > 1e-6
                else "necessary_reserve"
            )
        ),
    )
    if policy.carry_target_intents:
        audit["qp_capacity_planning_sessions"] = policy.intent_horizon_sessions
    return tuple(dec(v) for v in w), audit


def load_bundle(path, strategies):
    receipt = json.loads(Path(path).read_text())
    if (
        receipt["holdout_accessed"]
        or receipt["research_end_exclusive"] != "2025-01-01"
        or set(receipt["profiles"]) != set(strategies)
    ):
        raise ValueError("Unsafe invested allocation scope")
    certificates = {}
    for model, entries in receipt["certificates"].items():
        certificates[model] = {}
        for year, entry in entries.items():
            p = ROOT / entry["path"]
            checked_file(p, entry["sha256"])
            c = json.loads(p.read_text())
            if (
                not np.datetime64(c["last_label_known"])
                < np.datetime64(c["cutoff"])
                == np.datetime64(f"{year}-01-01")
                or int(year) > 2024
            ):
                raise ValueError("Future long-signal calibration")
            certificates[model][int(year)] = c
    engines = {}
    for name, profile in receipt["profiles"].items():
        if (
            profile["mode"] not in ["cash_reference", "invested"]
            or profile["cash_reserve"] != 0.01
        ):
            raise ValueError("Unregistered invested profile")
        engines[name] = partial(
            allocation, profile=profile, certificates=certificates[profile["model"]]
        )
    return engines, dict(
        bundle_sha256=digest(path),
        adapter_sha256=digest(ROOT / "src/quant_research/advanced_portfolio.py"),
        invested_adapter_sha256=digest(Path(__file__)),
        profiles=receipt["profiles"],
        certificates=receipt["certificates"],
    )
