"""Diagnostic execution only: never installed by the primary strategy entry.

Reuse the account, historical fees, price impact, board lots, T+1 and close NAV.
The explicit scenarios bypass matching capacity, and optionally quote/limit guards.
Never inflate observed volume to compute impact or construct portfolio targets.
"""

from dataclasses import replace
from datetime import datetime
from math import isfinite
from pathlib import Path
from collections import Counter
import pandas as pd
from quant_research.intraday_backtest import (
    Replay,
    Bar,
    Fill,
    OrderEvent,
    ZERO,
    dec,
    money,
    child_size,
    bar_reference,
)

MODES = {"uncapped_valid", "full_fill_impact", "full_fill_fee_only"}


class CounterfactualReplay(Replay):
    def __init__(
        self, settings, *, mode, diagnostic_path=None, last_day=None, **kwargs
    ):
        if mode not in MODES:
            raise ValueError("Unknown diagnostic execution mode")
        if not settings.reuse_sell_cash:
            raise ValueError(
                "This diagnostic requires the registered sell-first contract"
            )
        if mode == "full_fill_fee_only":
            settings = replace(
                settings,
                half_spread_bps=ZERO,
                impact_bps_at_cap=ZERO,
                half_spread_tick_floor=ZERO,
                smooth_impact_bps=ZERO,
                volatility_impact_coefficient=ZERO,
                st_exit_discount_bps=ZERO,
            )
        super().__init__(settings, **kwargs)
        self.mode, self.diagnostic_path, self.last_day = mode, diagnostic_path, last_day
        self.diagnostics = []

    def execute(self, bars):
        if self.phase != "orders":
            raise ValueError("Exactly one execution event per session")
        lookup = {}
        for bar in bars:
            if (
                bar.end != datetime.combine(self.day, self.settings.window_end)
                or bar.security_id in lookup
            ):
                raise ValueError("Wrong or duplicate diagnostic window")
            lookup[bar.security_id] = bar
        cash = self.cash
        positions, available, pending = (
            self.positions.copy(),
            self.available.copy(),
            self.pending.copy(),
        )
        used = Counter()
        fills = []
        events = []
        diagnostics = []
        ids = sorted(
            pending,
            key=lambda k: (
                self.orders[k].side == "buy",
                self.orders[k].submitted_at,
                k,
            ),
        )
        for oid in ids:
            order = self.orders[oid]
            sid = order.security_id
            left = pending[oid]
            bar = lookup.get(sid)
            raw_reason, raw_vwap = (
                ("missing_bar", ZERO) if bar is None else bar_reference(bar)
            )
            reason, base = raw_reason, raw_vwap
            fallback = False
            if self.mode != "uncapped_valid":
                reason, base = (
                    ("missing_bar", ZERO)
                    if bar is None
                    else bar_reference(
                        replace(
                            bar,
                            halted=False,
                            limits_known=True,
                            lower_limit=None,
                            upper_limit=None,
                        )
                    )
                )
                if reason:
                    reason, base = "", dec(order.reference_price)
                    fallback = True
            if bar is not None and bar.instrument_id != order.instrument_id:
                reason = "instrument_changed"
            if bar is not None and order.side == "buy" and bar.is_st:
                reason = "st_no_buy"
            if (
                not reason
                and self.settings.volatility_impact_coefficient
                and (
                    bar is None
                    or bar.daily_volatility is None
                    or bar.average_daily_amount is None
                    or not isfinite(bar.daily_volatility)
                    or not isfinite(bar.average_daily_amount)
                    or min(bar.daily_volatility, bar.average_daily_amount) <= 0
                )
            ):
                reason = "missing_impact_inputs"
            is_buy = order.side == "buy"
            holding = positions.get(sid, 0)
            inventory = available.get(sid, 0)
            fill = None
            if (
                not reason
                and self.mode == "uncapped_valid"
                and (
                    is_buy
                    and bar.upper_limit is not None
                    and dec(bar.low) >= dec(bar.upper_limit)
                    or not is_buy
                    and bar.lower_limit is not None
                    and dec(bar.high) <= dec(bar.lower_limit)
                )
            ):
                reason = "locked_limit"
            if not reason:
                quantity = left if is_buy else min(left, inventory)
                if quantity < left:
                    reason = "t_plus_one_or_inventory"
                quantity = child_size(
                    order.instrument_id,
                    order.side,
                    quantity,
                    holding,
                    parent=self.settings.split_parent_orders,
                )
                market_shares = max(0, int(bar.shares)) if bar is not None else 0
                base_cap = max(1, int(self.settings.participation * market_shares))
                st_discount = (
                    self.settings.st_exit_discount_bps
                    if bar is not None and bar.is_st and not is_buy
                    else ZERO
                )

                def priced(q):
                    return self._price(
                        order.side,
                        q,
                        base_cap,
                        used[sid],
                        base,
                        st_discount,
                        max(1, market_shares),
                        None if bar is None else bar.daily_volatility,
                        None if bar is None else bar.average_daily_amount,
                    )

                def feasible(q):
                    price, _, _ = priced(q)
                    if price <= 0:
                        return False, "nonpositive_price"
                    if self.mode == "uncapped_valid":
                        if (
                            bar.lower_limit is not None
                            and price < dec(bar.lower_limit)
                            or bar.upper_limit is not None
                            and price > dec(bar.upper_limit)
                        ):
                            return False, "price_band"
                        if order.limit_price is not None and (
                            price > dec(order.limit_price)
                            if is_buy
                            else price < dec(order.limit_price)
                        ):
                            return False, "order_limit"
                    fees, _ = self._fees(order, q, price, holding)
                    if is_buy and money(price * q) + fees.total > cash:
                        return False, "cash"
                    return True, ""

                if quantity:
                    ok, why = feasible(quantity)
                    if not ok:
                        reason = why
                        lo, hi = 0, quantity - 1
                        while lo < hi:
                            mid = (lo + hi + 1) // 2
                            # Fees must probe valid board child sizes just as in the primary engine.
                            q = child_size(
                                order.instrument_id,
                                order.side,
                                mid,
                                holding,
                                parent=self.settings.split_parent_orders,
                            )
                            if q == 0 or feasible(q)[0]:
                                lo = mid
                            else:
                                hi = mid - 1
                        quantity = child_size(
                            order.instrument_id,
                            order.side,
                            lo,
                            holding,
                            parent=self.settings.split_parent_orders,
                        )
                    if quantity:
                        price, impact, overflow = priced(quantity)
                        fees, children = self._fees(order, quantity, price, holding)
                        spread = self._spread(base)
                        fill = Fill(
                            self.day,
                            oid,
                            sid,
                            order.instrument_id,
                            order.side,
                            quantity,
                            price,
                            base,
                            dec(order.reference_price),
                            fees,
                            spread + impact + st_discount,
                            spread,
                            impact,
                            overflow,
                            st_discount,
                            children,
                        )
                        delta = (
                            -fill.notional - fees.total
                            if is_buy
                            else fill.notional - fees.total
                        )
                        if cash + delta < 0:
                            raise ValueError("Counterfactual cannot borrow")
                        cash += delta
                        positions[sid] = holding + (quantity if is_buy else -quantity)
                        if not is_buy:
                            available[sid] -= quantity
                        used[sid] += quantity
                        left -= quantity
                        fills.append(fill)
                else:
                    reason = reason or "lot_size"
            if left:
                pending[oid] = left
            else:
                pending.pop(oid)
            events.append(
                OrderEvent(
                    self.day,
                    oid,
                    "filled" if not left else "partial" if fill else "pending",
                    reason,
                    0 if fill is None else fill.shares,
                    left,
                )
            )
            diagnostics.append(
                dict(
                    trade_date=self.day,
                    order_id=oid,
                    security_id=sid,
                    mode=self.mode,
                    original_bar_reason=raw_reason,
                    original_window_shares=None if bar is None else bar.shares,
                    price_basis=(
                        "known_order_reference" if fallback else "observed_tail_vwap"
                    ),
                    base_price=float(base),
                    reference_price=float(order.reference_price),
                    actual_filled_shares=0 if fill is None else fill.shares,
                    remaining_shares=left,
                    reason=reason,
                )
            )
        self.positions = {sid: q for sid, q in positions.items() if q}
        self.pending, self.available, self.cash, self.phase = (
            pending,
            available,
            cash,
            "executed",
        )
        self.fills.extend(fills)
        self.events.extend(events)
        self.diagnostics.extend(diagnostics)
        return tuple(fills)

    def close(self, marks):
        mark = super().close(marks)
        if self.diagnostic_path is not None and self.day == self.last_day:
            Path(self.diagnostic_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(self.diagnostics).to_parquet(self.diagnostic_path, index=False)
        return mark
