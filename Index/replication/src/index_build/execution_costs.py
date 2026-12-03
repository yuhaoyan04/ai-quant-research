"""Fund cash trades using side-specific fees and a liquidity-based cost proxy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def public_rates(day):
    """Return A-share sell stamp duty and bilateral transfer fee, in basis points."""
    day = pd.to_datetime(day)
    if np.any(pd.isna(day)) or np.any(day < pd.Timestamp("2020-01-01")):
        raise ValueError("The modeled A-share fee schedule starts in 2020")
    return np.where(day < pd.Timestamp("2023-08-28"), 10., 5.), np.where(day < pd.Timestamp("2022-04-29"), .2, .1)


@dataclass(frozen=True)
class CostModel:
    commission_bp: float = 3.
    half_spread_bp: float = 3.
    impact_coefficient: float = .5

    def __post_init__(self):
        values = (self.commission_bp, self.half_spread_bp, self.impact_coefficient)
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Expected finite nonnegative costs")


def execute_funded(holding, cash, target, buy_allowed, sell_allowed, capacity, adv, daily_volatility, *, day, model):
    """Charge costs while sizing trades. Holdings and notional are in CNY at the reference mark."""
    holding, target, capacity, adv, daily_volatility = (
        np.asarray(values, dtype=float) for values in (holding, target, capacity, adv, daily_volatility)
    )
    if (holding.ndim != 1 or not all(values.shape == holding.shape for values in
            (target, capacity, adv, daily_volatility, np.asarray(buy_allowed), np.asarray(sell_allowed)))
            or not np.isfinite(cash) or cash < 0 or not np.isfinite(holding).all()
            or not np.isfinite(target).all() or (holding < 0).any() or (target < 0).any()):
        raise ValueError("Invalid execution portfolio, market or budget")
    before = holding.sum() + cash
    if before <= 0:
        raise ValueError("Execution requires a positive NAV")
    is_quoted = np.isfinite(adv) & (adv > 0) & np.isfinite(daily_volatility) & (daily_volatility >= 0)
    max_fill = np.where(is_quoted & np.isfinite(capacity), np.minimum(capacity, adv).clip(min=0), 0)
    delta = target * before - holding
    sells = np.where(sell_allowed, np.minimum((-delta).clip(min=0), max_fill), 0)
    requested_buys = np.where(buy_allowed, np.minimum(delta.clip(min=0), max_fill), 0)
    safe_adv = np.where(is_quoted, adv, 1.)
    impact = np.where(is_quoted, model.impact_coefficient * daily_volatility / np.sqrt(safe_adv), 0.)
    stamp_bp, transfer_bp = public_rates(day)

    def fees(notional, sell):
        traded = notional.sum()
        return np.array([
            traded * model.commission_bp / 10000,
            traded * stamp_bp * sell / 10000,
            traded * transfer_bp / 10000,
            traded * model.half_spread_bp / 10000,
            impact @ (notional ** 1.5),
        ])

    sell_fees = fees(sells, True)
    after_sells = cash + sells.sum() - sell_fees.sum()
    if after_sells < 0 or sell_fees.sum() > sells.sum():
        raise ValueError("Sell costs exceed proceeds under these inputs")
    buy_scale = 1.
    requested_fees = fees(requested_buys, False)
    linear_cash = requested_buys.sum() + requested_fees[:-1].sum()
    impact_cash = requested_fees[-1]
    if linear_cash + impact_cash > after_sells:
        lo, hi = 0., 1.
        for _ in range(42):
            mid = (lo + hi) / 2
            if linear_cash * mid + impact_cash * mid ** 1.5 <= after_sells:
                lo = mid
            else:
                hi = mid
        buy_scale = lo
    buys = requested_buys * buy_scale
    buy_fees = fees(buys, False)
    post_cash = max(0., after_sells - (buys.sum() + buy_fees.sum()))
    total = sell_fees + buy_fees
    holdings = holding + buys - sells
    if not np.isclose(holdings.sum() + post_cash + total.sum(), before, rtol=1e-12, atol=1e-6):
        raise RuntimeError("Execution ledger failed to reconcile")
    return holdings, post_cash, buys, sells, total
