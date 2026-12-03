"""Map causal forecasts and actual long holdings to sleeve target shares."""

from pathlib import Path
import numpy as np
from quant_research.intraday_backtest import child_size, dec
from run_close1d_research_replay import reference
from portfolio_policy_v45 import economic_members, solve_sleeve


def plan(
    *,
    account,
    today,
    marks,
    ranked,
    old_names,
    active_targets,
    all_targets,
    alpha,
    risk,
    signal,
    capital,
    spec,
    portfolio,
    rho,
    age=0,
    alpha_origin=None,
):
    names = list(
        dict.fromkeys(
            [
                *ranked[: portfolio["candidate_rank"]],
                *[sid for sid in old_names if sid in ranked],
            ]
        )
    )
    if not names:
        return {}, [], dict(status="empty", planned_budget=0.0, swaps=0), []
    est = risk.at(signal, names)
    if est["source_date"] > np.datetime64(signal):
        raise ValueError("Future portfolio risk")
    price = np.array([float(reference(today[sid])[0]) for sid in names])
    mu = np.array([alpha[sid] for sid in names])
    remaining = 5 - age
    if not 1 <= remaining <= 5:
        raise ValueError("Expired sleeve signal")
    persistence = rho if spec["decay"] else 1.0
    profile = persistence ** np.arange(5)
    mu = mu * profile[age:].sum() / profile.sum()
    pos = np.array(
        [
            account.positions.get(sid, 0) * price[i] / capital
            for i, sid in enumerate(names)
        ]
    )
    all_beta_names = list(account.positions)
    all_beta_est = risk.at(signal, all_beta_names) if all_beta_names else None
    portfolio_beta = sum(
        account.positions[sid]
        * marks.get(sid, account.prices.get(sid, 0))
        / capital
        * all_beta_est["beta"][i]
        for i, sid in enumerate(all_beta_names)
    )
    # Allocate shared actual inventory proportionally to pending sleeve targets;
    # only the physical account owns shares. No sleeve can invent filled shares.
    total = {sid: sum(sl.get(sid, 0) for sl in all_targets) for sid in names}
    fraction = np.array(
        [
            min(1.0, active_targets.get(sid, 0) / total[sid]) if total[sid] > 0 else 0.0
            for sid in names
        ]
    )
    old = pos * fraction
    passive = pos - old
    passive_beta = portfolio_beta - float(est["beta"] @ old)
    budget = portfolio["stock_budget"] / portfolio["sleeves"]
    slot = budget / portfolio["names"]
    low = []
    mean = []
    fallback = []
    source = []
    for i, sid in enumerate(names):
        row = today[sid]
        valid = np.isfinite(row.forecast_low) and np.isfinite(row.forecast_mean)
        if (
            row.forecast_source is not None
            and not __import__("pandas").isna(row.forecast_source)
            and np.datetime64(row.forecast_source) > np.datetime64(signal)
        ):
            raise ValueError("Today volume entered planner")
        proxy = 0.01 * est["adv"][i] / price[i]
        low.append(max(0, float(row.forecast_low)) if valid else proxy)
        mean.append(max(0, float(row.forecast_mean)) if valid else proxy)
        fallback.append(not valid)
        source.append(row.forecast_source)
    low = np.array(low)
    mean = np.array(mean)
    cap = portfolio["capacity_participation"] * low * price / capital
    spread = np.maximum(0.0002, 0.005 / price)
    size = np.maximum(slot * capital, price * 100)
    bc = (
        np.array(
            [
                float(
                    account.pricer.settings.fees.quote(
                        account.day, today[sid].instrument_id, "buy", dec(size[i])
                    ).total
                )
                / size[i]
                for i, sid in enumerate(names)
            ]
        )
        + spread
    )
    sc = (
        np.array(
            [
                float(
                    account.pricer.settings.fees.quote(
                        account.day, today[sid].instrument_id, "sell", dec(size[i])
                    ).total
                )
                / size[i]
                for i, sid in enumerate(names)
            ]
        )
        + spread
    )
    impact = (2 / 3) * 0.5 * est["sigma"] * np.sqrt(size / np.maximum(est["adv"], 1.0))
    k = impact / slot
    bc *= portfolio["cost_multiplier"]
    sc *= portfolio["cost_multiplier"]
    k *= portfolio["cost_multiplier"]
    upper = np.minimum(
        np.full(len(names), portfolio["sleeve_name_limit_multiple"] * slot),
        np.maximum(0.02 - passive, 0),
    )
    swaps = 0
    if spec["policy"] == "swap":
        selected, swaps = economic_members(
            names,
            old_names,
            mu,
            est["beta"],
            est["residual"],
            pos,
            portfolio_beta,
            est["market_variance"],
            bc + impact,
            sc + impact,
            count=portfolio["names"],
            weight=slot,
            risk_aversion=portfolio["risk_aversion"],
        )
        wanted = set(selected)
        weights = np.array([slot if sid in wanted else 0 for sid in names])
        status = "greedy_positive_net_swaps"
        residual = 0.0
        planned = float(weights.sum())
        retries = 0
    else:
        solution = solve_sleeve(
            mu,
            old,
            passive,
            est["beta"],
            est["residual"],
            est["market_variance"],
            bc,
            sc,
            k,
            budget=budget,
            upper=upper,
            capacity=cap if spec["capacity"] else None,
            horizon=remaining if spec["horizon"] > 1 else 1,
            holding_days=remaining,
            rho=rho if spec["decay"] else 1.0,
            risk_aversion=portfolio["risk_aversion"],
            passive_beta=passive_beta,
        )
        weights = solution.weights
        status = solution.status
        residual = solution.residual
        planned = solution.budget
        retries = solution.retries
    new = {}
    for i, sid in enumerate(names):
        q = child_size(
            today[sid].instrument_id,
            "buy",
            int(max(0, weights[i]) * capital / price[i]),
            0,
            parent=True,
        )
        prior = active_targets.get(sid, 0)
        # Common share buffer applies only to equal-slot membership replacement.
        # Optimized targets already pay turnover costs; a second buffer would
        # violate optimized capacity/budget constraints.
        if (
            spec["policy"] == "swap"
            and prior > 0
            and abs(q - prior) <= portfolio["resize_band"] * prior
        ):
            q = prior
        if q:
            new[sid] = q
    chosen = [sid for sid in names if sid in new]
    diagnostics = dict(
        status=status,
        retries=retries,
        planned_budget=planned,
        swaps=swaps,
        residual=residual,
        forecast_fallbacks=int(sum(fallback)),
        candidate_names=len(names),
        rho=rho if spec["decay"] else 1.0,
        target_names=len(new),
        unrounded_weight_sum=float(weights.sum()),
        forecast_capacity_binding=bool(spec["capacity"]),
    )
    details = [
        dict(
            security_id=sid,
            trade_date=account.day,
            signal_date=signal,
            alpha_origin_date=alpha_origin or signal,
            remaining_sessions=remaining,
            horizon=remaining if spec["horizon"] > 1 else 1,
            forecast_source=source[i],
            forecast_fallback=fallback[i],
            forecast_mean=float(mean[i]),
            forecast_low=float(low[i]),
            known_price=float(price[i]),
            mu5=float(mu[i]),
            old_weight=float(old[i]),
            passive_weight=float(passive[i]),
            target_weight=float(weights[i]),
            target_shares=new.get(sid, 0),
            capacity_weight=float(cap[i]),
            name_upper=float(upper[i]),
            rho=diagnostics["rho"],
            solver_status=status,
        )
        for i, sid in enumerate(names)
    ]
    return new, chosen, diagnostics, details
