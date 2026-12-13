"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy.optimize import minimize_scalar


def public_rates(day):
    """Return A-share sell stamp duty and bilateral transfer fee, in basis points."""
    day = pd.to_datetime(day)
    if np.any(pd.isna(day)) or np.any(day < pd.Timestamp("2020-01-01")):
        raise ValueError("The modeled A-share fee schedule starts in 2020")
    return np.where(day < pd.Timestamp("2023-08-28"), 10.0, 5.0), np.where(
        day < pd.Timestamp("2022-04-29"), 0.2, 0.1
    )


@dataclass(frozen=True)
class CostModel:
    commission_bp: float = 3.0
    half_spread_bp: float = 3.0
    impact_coefficient: float = 0.5
    add_exchange_fees: bool = False

    def __post_init__(self):
        values = (self.commission_bp, self.half_spread_bp, self.impact_coefficient)
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Expected finite nonnegative costs")

    def effective_commission_bp(self, day):
        """Inclusive commission, optionally adding Shanghai/Shenzhen pass-through fees."""
        if not self.add_exchange_fees:
            return self.commission_bp
        handling_bp = 0.487 if pd.Timestamp(day) < pd.Timestamp("2023-08-28") else 0.341
        return self.commission_bp + handling_bp + 0.2


def impact_terms(adv, volatility, model):
    valid = np.isfinite(adv) & (adv > 0) & np.isfinite(volatility) & (volatility >= 0)
    coeff = np.zeros_like(adv, dtype=float)
    coeff[valid] = model.impact_coefficient * volatility[valid] / np.sqrt(adv[valid])
    return valid, coeff


def affordable_scale(linear_cash, impact_cash, budget):
    """Scale a set of orders to fit cash with a concave per-share impact rate."""
    if linear_cash + impact_cash <= budget:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(42):
        mid = (lo + hi) / 2
        if linear_cash * mid + impact_cash * mid**1.5 <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def cost_aware_scale(
    benchmark,
    target,
    holding,
    cash,
    adv,
    volatility,
    *,
    day,
    model,
    target_penalty_bp,
    capacity=None,
    shortfall_penalty_bp=0.0,
    valuation_nav=None,
):
    """Find the least costly tilt along the line from benchmark to the admitted target."""
    b, w, h, volume, vol = (
        np.asarray(x, dtype=float)
        for x in (benchmark, target, holding, adv, volatility)
    )
    nav = h.sum() + cash if valuation_nav is None else valuation_nav
    if (
        b.ndim != 1
        or any(x.shape != b.shape for x in (w, h, volume, vol))
        or not np.isfinite(np.r_[b, w, h, cash, target_penalty_bp, nav]).all()
        or min(cash, target_penalty_bp) < 0
        or nav <= 0
        or (np.r_[b, w, h] < 0).any()
        or not np.allclose([b.sum(), w.sum()], 1.0, rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "A normalized target, current account and a nonnegative tilt penalty are required"
        )
    if capacity is not None:
        capacity = np.asarray(capacity, dtype=float)
        if (
            capacity.shape != b.shape
            or not np.isfinite(capacity).all()
            or (capacity < 0).any()
            or not np.isfinite(shortfall_penalty_bp)
            or shortfall_penalty_bp < 0
        ):
            raise ValueError(
                "Capacity forecasts and shortfall penalty must be finite and nonnegative"
            )
    active = w - b
    valid, impact = impact_terms(volume, vol, model)
    if not active.any() or not valid[active != 0].all():
        # Preserve the frozen target when active-trade costs cannot be estimated.
        return 1.0, 0.0
    stamp, transfer = public_rates(day)
    linear = model.effective_commission_bp(day) + model.half_spread_bp + transfer

    def cost_bp(scale):
        q = (b + scale * active) * nav - h
        return (
            linear * np.abs(q).sum()
            + stamp * np.maximum(-q, 0).sum()
            + 1e4 * (impact @ (np.abs(q) ** 1.5))
        ) / nav

    def objective(scale):
        shortfall = 0.0
        if capacity is not None:
            desired = np.abs((b + scale * active) * nav - h)
            shortfall = (
                shortfall_penalty_bp * np.maximum(desired - capacity, 0).sum() / nav
            )
        return target_penalty_bp * (1 - scale) ** 2 + cost_bp(scale) + shortfall

    result = minimize_scalar(
        objective, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-7}
    )
    if not result.success:
        raise RuntimeError("Cost-aware tilt search did not converge")
    scale = min((1.0, 0.0, result.x), key=objective)
    return float(scale), float(cost_bp(1.0) - cost_bp(scale))


def execute_funded(
    holding,
    cash,
    target,
    buy_allowed,
    sell_allowed,
    capacity,
    adv,
    daily_volatility,
    *,
    day,
    model,
    diagnostics=None,
    reuse_sale_proceeds=True,
    reserved_buy_fraction=1.0,
):
    """Charge costs while sizing trades. Holdings and notional are in CNY at the reference mark."""
    holding, target, capacity, adv, daily_volatility = (
        np.asarray(values, dtype=float)
        for values in (holding, target, capacity, adv, daily_volatility)
    )
    if (
        holding.ndim != 1
        or not all(
            values.shape == holding.shape
            for values in (
                target,
                capacity,
                adv,
                daily_volatility,
                np.asarray(buy_allowed),
                np.asarray(sell_allowed),
            )
        )
        or not np.isfinite(cash)
        or cash < 0
        or not 0 <= reserved_buy_fraction <= 1
        or not np.isfinite(holding).all()
        or not np.isfinite(target).all()
        or (holding < 0).any()
        or (target < 0).any()
    ):
        raise ValueError("Invalid execution portfolio, market or budget")
    before = holding.sum() + cash
    if before <= 0:
        raise ValueError("Execution requires a positive NAV")
    is_quoted, impact = impact_terms(adv, daily_volatility, model)
    max_fill = np.where(
        is_quoted & np.isfinite(capacity), np.minimum(capacity, adv).clip(min=0), 0
    )
    delta = target * before - holding
    sells = np.where(
        sell_allowed, np.minimum((-delta).clip(min=0), np.minimum(max_fill, holding)), 0
    )
    requested_buys = np.where(buy_allowed, np.minimum(delta.clip(min=0), max_fill), 0)
    stamp_bp, transfer_bp = public_rates(day)
    commission_bp = model.effective_commission_bp(day)

    def fees(notional, sell):
        traded = notional.sum()
        return np.array(
            [
                traded * commission_bp / 10000,
                traded * stamp_bp * sell / 10000,
                traded * transfer_bp / 10000,
                traded * model.half_spread_bp / 10000,
                impact @ (notional**1.5),
            ]
        )

    sell_fees = fees(sells, True)
    after_sells = cash + sells.sum() - sell_fees.sum()
    if after_sells < 0 or sell_fees.sum() > sells.sum():
        raise ValueError("Sell costs exceed proceeds under these inputs")
    reserved_buys = np.minimum(
        requested_buys, delta.clip(min=0) * reserved_buy_fraction
    )
    requested_fees = fees(reserved_buys, False)
    linear_cash = reserved_buys.sum() + requested_fees[:-1].sum()
    buy_budget = after_sells if reuse_sale_proceeds else cash
    buy_scale = affordable_scale(linear_cash, requested_fees[-1], buy_budget)
    buys = reserved_buys * buy_scale
    buy_fees = fees(buys, False)
    post_cash = max(0.0, after_sells - (buys.sum() + buy_fees.sum()))
    total = sell_fees + buy_fees
    holdings = holding + buys - sells
    if not np.isclose(
        holdings.sum() + post_cash + total.sum(), before, rtol=1e-12, atol=1e-6
    ):
        raise RuntimeError("Execution ledger failed to reconcile")
    if diagnostics is not None:
        priced = is_quoted & np.isfinite(capacity)
        direction = np.where(delta > 0, buy_allowed, sell_allowed)
        eligible = priced & direction
        absolute = np.abs(delta)
        eligible_requested = absolute[eligible].sum()
        capacity_fill = requested_buys.sum() + sells.sum()
        diagnostics.update(
            desired_cny=absolute.sum(),
            missing_input_cny=absolute[~priced].sum(),
            direction_blocked_cny=absolute[priced & ~direction].sum(),
            capacity_blocked_cny=max(0.0, eligible_requested - capacity_fill),
            cash_blocked_cny=max(0.0, requested_buys.sum() - buys.sum()),
            filled_cny=buys.sum() + sells.sum(),
            open_nav_cny=before,
        )
        partition = (
            diagnostics["missing_input_cny"]
            + diagnostics["direction_blocked_cny"]
            + diagnostics["capacity_blocked_cny"]
            + diagnostics["cash_blocked_cny"]
            + diagnostics["filled_cny"]
        )
        if not np.isclose(partition, diagnostics["desired_cny"], rtol=1e-11, atol=1e-6):
            raise RuntimeError(
                "Requested notional does not reconcile to fill and blockers"
            )
    return holdings, post_cash, buys, sells, total
