"""Versioned allocation adapter; execution, fees and actual ledgers stay shared."""

from collections import Counter
from functools import partial
import json
from pathlib import Path
import numpy as np

from quant_research.ingest import ROOT
from quant_research.intraday_backtest import dec
from quant_research.portfolio_allocation_v34 import allocation as legacy_allocation
from quant_research.portfolio_cash_qp import solve_cash_allocation
from quant_research.research_review import checked_file, digest
from quant_research.statistical_risk import read_statistical_risk, project_risk_line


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
    statistical_risk
):
    if profile["risk_mode"] == "legacy" and profile["vol_target"] is None:
        return legacy_allocation(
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
    if not names or budget <= 0:
        return (), dict(qp_status="empty", qp_fallback=False, qp_exposure=0.0)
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

    def value(sid, qty):
        quote = reference(today.get(sid))
        price = quote[0] if quote else account.prices.get(sid, 0)
        return float(qty * price)

    old = np.array(
        [value(sid, sleeve.positions.get(sid, 0)) / float(budget) for sid in names]
    )
    p = np.array([value(sid, passive.get(sid, 0)) / float(nav) for sid in universe])
    if profile["risk_mode"] == "pca":
        loading, diagonal, risk_date = statistical_risk.at(signal, universe)
    elif profile["risk_mode"] == "legacy":
        loading = est["beta"][:, None] * np.sqrt(est["market_variance"])
        diagonal = est["residual"]
        risk_date = est["source_date"]
    else:
        raise ValueError("Unknown risk adapter")
    if np.datetime64(risk_date) > np.datetime64(signal):
        raise ValueError("Future risk snapshot")
    cov = 5 * (loading[:n] @ loading[:n].T + np.diag(diagonal[:n]))
    gradient = 5 * (loading[:n] @ (loading.T @ p) + diagonal[:n] * p[:n])
    if signal not in market_views:
        raise ValueError("Missing matured market view")
    raw = scores.select(names, "raw", 1.0)
    mu = policy.qp_alpha_shrinkage * np.clip(raw, -0.05, 0.05) + est["beta"][
        :n
    ] * policy.qp_market_shrinkage * np.clip(market_views[signal], -0.02, 0.02)
    window = liquidity_history.amounts(signal, names)
    missing = window <= 0
    window = np.where(missing, 0.01 * est["adv"][:n], window)
    cap = np.maximum(window * 0.05 / float(budget), 0)
    buy_cost = []
    sell_cost = []
    for i, sid in enumerate(names):
        price = float(reference(today.get(sid))[0])
        code = today[sid].instrument_id
        size = max(float(budget) / n, price * 100)
        spread = max(0.0002, 0.005 / price)
        impact = (
            (2 / 3) * 0.5 * est["sigma"][i] * np.sqrt(size / max(est["adv"][i], 1.0))
        )
        preference = policy.optimizer_turnover_bps / 10000
        buy_cost.append(
            float(
                account.settings.fees.quote(account.day, code, "buy", dec(size)).total
            )
            / size
            + spread
            + impact
            + preference
        )
        sell_cost.append(
            float(
                account.settings.fees.quote(account.day, code, "sell", dec(size)).total
            )
            / size
            + spread
            + impact
            + preference
        )
    limits = np.minimum(
        np.full(n, 2 / n), np.maximum(0.02 - p[:n], 0) * float(nav / budget)
    )
    cash = max(0, min(float(sleeve.cash), float(account.cash)) - 5 * n) / (
        1.012 * float(budget)
    )
    result = solve_cash_allocation(
        mu,
        cov,
        gradient,
        old,
        risk_aversion=policy.optimizer_risk_aversion,
        sleeve_fraction=float(budget / nav),
        buy_cost=buy_cost,
        sell_cost=sell_cost,
        capacity=cap,
        buying_cash=cash,
        name_limit=limits,
    )
    weights = result.weights
    audit = dict(
        qp_status=result.status,
        qp_fallback=result.fallback,
        qp_primal_residual=result.primal_residual,
        qp_dual_residual=result.dual_residual,
        qp_iterations=result.iterations,
        qp_retries=result.retries,
        qp_available_buy_fraction=cash,
        qp_forecast_capacity_fallbacks=int(missing.sum()),
        qp_risk_source_date=str(est["source_date"]),
        qp_market_mean=float(
            policy.qp_market_shrinkage * np.clip(market_views[signal], -0.02, 0.02)
        ),
        statistical_risk_source_date=str(risk_date),
        risk_model=profile["risk_mode"],
    )
    if profile["vol_target"] is not None:
        weights, guard = project_risk_line(
            weights,
            np.maximum(0, old - cap),
            p,
            float(budget / nav),
            loading,
            diagonal,
            profile["vol_target"],
        )
        audit.update(guard)
    audit.update(
        qp_exposure=float(weights.sum()),
        qp_intended_buy_fraction=float(np.maximum(weights - old, 0).sum()),
    )
    return tuple(dec(w) for w in weights), audit


def load_allocator_bundle(path, strategies):
    path = Path(path)
    receipt = json.loads(path.read_text())
    if receipt["holdout_accessed"] or receipt["research_end_exclusive"] != "2025-01-01":
        raise ValueError("Unsafe allocation adapter scope")
    if receipt.get("adapter_type") == "invested_v39":
        from quant_research.invested_allocation import load_bundle

        return load_bundle(path, strategies)
    risk_path = ROOT / receipt["risk"]["path"]
    checked_file(risk_path, receipt["risk"]["sha256"])
    risk = read_statistical_risk(risk_path)
    if risk.dates.max() >= np.datetime64("2025-01-01"):
        raise ValueError("Statistical risk crossed sealed boundary")
    if set(receipt["profiles"]) != set(strategies):
        raise ValueError("Allocation adapter profiles do not cover policies exactly")
    engines = {}
    for name, profile in receipt["profiles"].items():
        if (
            profile["risk_mode"] not in {"pca", "legacy"}
            or profile["vol_target"] is not None
            and not 0 < profile["vol_target"] <= 1
        ):
            raise ValueError("Invalid risk budget profile")
        engines[name] = partial(allocation, profile=profile, statistical_risk=risk)
    provenance = dict(
        bundle_sha256=digest(path),
        risk_sha256=digest(risk_path),
        adapter_sha256=digest(Path(__file__)),
        profiles=receipt["profiles"],
    )
    return engines, provenance
