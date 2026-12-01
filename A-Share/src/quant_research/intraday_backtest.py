"""Causal single-window execution replay with integer shares and CNY accounting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from math import isfinite, sqrt
from numbers import Integral
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import yaml

from quant_research.ingest import ROOT


CONFIG = ROOT / "config/intraday_backtest.yaml"
CENT = Decimal("0.01")
ZERO = Decimal("0.00")
BPS = Decimal(10_000)


def dec(value: float | int | Decimal) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Expected a finite quantity or price")
    return result


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def venue(code: str) -> str:
    prefix, _, symbol = code.partition(".")
    if prefix not in {"sh", "sz", "bj"} or len(symbol) != 6 or not symbol.isascii() or not symbol.isdecimal():
        raise ValueError(f"Unsupported A-share code {code}")
    return prefix


def lot_rules(code: str) -> tuple[int, int, int]:
    market = venue(code)
    if market == "bj":
        return 100, 1, 1_000_000
    if code.startswith(("sh.688", "sh.689")):
        return 200, 1, 100_000
    return 100, 100, 1_000_000


def child_size(code: str, side: str, cap: int, inventory: int, *, parent: bool = False) -> int:
    minimum, step, maximum = lot_rules(code)
    if not parent:
        cap = min(cap, maximum)
    if side == "sell" and 0 < inventory <= cap:
        return inventory
    return 0 if cap < minimum else minimum + ((cap - minimum) // step) * step


def split_parent_quantity(code: str, quantity: int, *, closing: bool = False) -> tuple[int, ...]:
    """Split an executed parent into valid configured limit-order quantities."""
    minimum, step, maximum = lot_rules(code)
    if not isinstance(quantity, Integral) or quantity <= 0:
        raise ValueError("Positive integer executed quantity required")
    if not closing and (quantity < minimum or (quantity - minimum) % step):
        raise ValueError("Executed parent violates quantity rules")
    count, tail = divmod(int(quantity), maximum)
    sizes = [maximum] * count
    if tail:
        if tail < minimum and not closing and sizes:
            transfer = ((minimum - tail + step - 1) // step) * step
            sizes[-1] -= transfer
            tail += transfer
        sizes.append(tail)
    if any(q > maximum or q <= 0 or (q < minimum and not (closing and i == len(sizes)-1))
           or (q >= minimum and (q - minimum) % step and not (closing and i == len(sizes)-1))
           for i, q in enumerate(sizes)):
        raise ValueError("Cannot split executed parent into valid child quantities")
    return tuple(sizes)


@dataclass(frozen=True)
class Fees:
    commission: Decimal = ZERO
    stamp: Decimal = ZERO
    transfer: Decimal = ZERO
    fixed: Decimal = ZERO
    handling_in_commission: Decimal = ZERO
    regulatory_in_commission: Decimal = ZERO

    @property
    def total(self) -> Decimal:
        return self.commission + self.stamp + self.transfer + self.fixed


@dataclass(frozen=True)
class FeeSchedule:
    start: date
    end_exclusive: date
    broker_net_bps: Decimal
    commission_min: Decimal
    regulatory_bps: Decimal
    handling: dict[str, tuple[tuple[date, Decimal], ...]]
    stamp_sell: tuple[tuple[date, Decimal], ...]
    transfer: dict[str, tuple[tuple[date, Decimal], ...]]
    fixed_round_trip_bps: Decimal | None
    broker_net_schedule: tuple[tuple[date, Decimal], ...] = ()

    @staticmethod
    def rate(schedule: tuple[tuple[date, Decimal], ...], day: date) -> Decimal:
        for effective, rate in reversed(schedule):
            if effective <= day:
                return rate
        raise ValueError(f"No published fee schedule for {day}")

    def validate_day(self, day: date) -> None:
        if not self.start <= day < self.end_exclusive:
            raise ValueError(f"Fee schedule does not cover {day}")

    def quote(self, day: date, code: str, side: str, notional: Decimal) -> Fees:
        self.validate_day(day)
        market = venue(code)
        if not notional.is_finite() or notional <= 0 or side not in {"buy", "sell"}:
            raise ValueError("Expected a positive notional and a valid order side")
        transfer_bps = self.rate(self.transfer[market], day)
        if self.fixed_round_trip_bps is not None:
            return Fees(fixed=money(notional * self.fixed_round_trip_bps / (2 * BPS)))
        stamp_bps = self.rate(self.stamp_sell, day) if side == "sell" else ZERO
        handling_bps = self.rate(self.handling[market], day)
        handling = money(notional * handling_bps / BPS)
        regulatory = money(notional * self.regulatory_bps / BPS)
        broker_bps = self.rate(self.broker_net_schedule, day) if self.broker_net_schedule else self.broker_net_bps
        broker = money(notional * broker_bps / BPS)
        return Fees(
            commission=max(self.commission_min, broker + handling + regulatory),
            stamp=money(notional * stamp_bps / BPS),
            transfer=money(notional * transfer_bps / BPS),
            handling_in_commission=handling,
            regulatory_in_commission=regulatory,
        )


@dataclass(frozen=True)
class ReplaySettings:
    cutoff: time
    window_end: time
    participation: Decimal
    half_spread_bps: Decimal
    impact_bps_at_cap: Decimal
    fees: FeeSchedule
    initial_cash: Decimal
    annualization: int
    annual_risk_free_rate: float
    max_participation: Decimal | None = None
    reuse_sell_cash: bool = False
    st_exit_discount_bps: Decimal = ZERO
    split_parent_orders: bool = False
    average_fill_price: bool = False
    fee_scope: str = "parent"
    half_spread_tick_floor: Decimal = ZERO
    smooth_impact_bps: Decimal = ZERO
    volatility_impact_coefficient: Decimal = ZERO
    touched_limit_capacity_fraction: Decimal = Decimal(1)


def load_settings(path: Path = CONFIG, *, participation: float | None = None,
                  slippage: str = "adverse", fee_mode: str = "historical") -> ReplaySettings:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if fee_mode not in {"historical", "fixed_20bp"} or cfg["timezone"] != "Asia/Shanghai":
        raise ValueError("Unsupported fee or clock setting")
    f = cfg["fee_scenarios"]

    def sequence(rows: list[dict]) -> tuple[tuple[date, Decimal], ...]:
        r = tuple((row["start"], dec(row["bps"])) for row in rows)
        if not r or sorted({d for d, _ in r}) != [d for d, _ in r] or any(rate < 0 for _, rate in r):
            raise ValueError("Fee schedules must be ordered, unique and nonnegative")
        return r

    broker_schedule = sequence(f["broker_net_schedule"]) if "broker_net_schedule" in f else ()
    if broker_schedule and broker_schedule[0][0] > cfg["research_start"]:
        raise ValueError("Broker rates must cover the start of the replay")
    schedule = FeeSchedule(
        cfg["research_start"], cfg["research_end_exclusive"], dec(f["broker_net_commission_bps"]),
        money(dec(f["commission_min_cny"])), dec(f["regulatory_bps"]),
        {key: sequence(value) for key, value in f["handling"].items()}, sequence(f["stamp_duty_sell"]),
        {key: sequence(value) for key, value in f["transfer"].items()},
        dec(f["comparison_fixed_round_trip_bps"]) if fee_mode == "fixed_20bp" else None,
        broker_schedule,
    )
    s = cfg["slippage_scenarios"][slippage]
    result = ReplaySettings(time.fromisoformat(cfg["submission_before"]), time.fromisoformat(cfg["window_end"]),
                            dec(cfg["base_participation"] if participation is None else participation),
                            dec(s["half_spread_bps"]), dec(s["impact_bps_at_cap"]), schedule,
                            money(dec(cfg["initial_cash_cny"])), cfg["annualization"], cfg["annual_risk_free_rate"],
                            dec(s["max_participation"]) if "max_participation" in s else None,
                            s.get("reuse_sell_cash", False))
    if (result.max_participation is not None and not 0 < result.max_participation <= 1
            or not isinstance(result.reuse_sell_cash, bool)):
        raise ValueError("Expected a participation cap in (0, 1] and a valid cash policy")
    if (not 0 < result.participation <= 1 or result.cutoff >= result.window_end
            or min(result.half_spread_bps, result.impact_bps_at_cap, schedule.broker_net_bps, schedule.regulatory_bps,
                   schedule.commission_min, schedule.fixed_round_trip_bps or ZERO) < 0
            or result.half_spread_bps + result.impact_bps_at_cap >= BPS
            or result.initial_cash <= 0 or result.annualization < 1
            or not isfinite(result.annual_risk_free_rate) or result.annual_risk_free_rate <= -1):
        raise ValueError("Invalid execution assumptions")
    return result


@dataclass(frozen=True)
class Order:
    order_id: str
    security_id: str
    instrument_id: str
    side: str
    shares: int
    signal_date: date
    submitted_at: datetime
    reference_at: datetime
    reference_price: float
    limit_price: float | None = None


@dataclass(frozen=True)
class Bar:
    security_id: str
    instrument_id: str
    end: datetime
    shares: int
    amount: float
    low: float
    high: float
    data_valid: bool
    limits_known: bool
    lower_limit: float | None = None
    upper_limit: float | None = None
    halted: bool = False
    is_st: bool = False
    daily_volatility: float | None = None
    average_daily_amount: float | None = None


@dataclass(frozen=True)
class Action:
    """A verified, effective cash or share entitlement supplied by the caller."""

    action_id: str
    security_id: str
    cash: Decimal = ZERO
    shares_delta: int = 0


@dataclass(frozen=True)
class Fill:
    day: date
    order_id: str
    security_id: str
    instrument_id: str
    side: str
    shares: int
    price: Decimal
    window_vwap: Decimal
    reference_price: Decimal
    fees: Fees
    modeled_bps: Decimal
    half_spread_bps: Decimal = ZERO
    impact_bps: Decimal = ZERO
    overflow_shares: int = 0
    st_exit_discount_bps: Decimal = ZERO
    fee_child_count: int = 1

    @property
    def notional(self) -> Decimal:
        return money(self.price * self.shares)

    @property
    def market_move(self) -> Decimal:
        return (1 if self.side == "buy" else -1) * self.shares * (self.window_vwap - self.reference_price)

    @property
    def execution_slippage(self) -> Decimal:
        return (1 if self.side == "buy" else -1) * self.shares * (self.price - self.window_vwap)


@dataclass(frozen=True)
class OrderEvent:
    day: date
    order_id: str
    status: str
    reason: str
    filled: int
    remaining: int


@dataclass(frozen=True)
class AccountMark:
    day: date
    nav: Decimal
    cash: Decimal
    market_value: Decimal
    stale_positions: tuple[str, ...]


def bar_reference(bar: Bar) -> tuple[str, Decimal]:
    if bar.halted:
        return "halted", ZERO
    if not bar.limits_known:
        return "unknown_limits", ZERO
    if not bar.data_valid or not isinstance(bar.shares, Integral) or bar.shares < 0:
        return "invalid_bar", ZERO
    if not all(x is not None and isfinite(x) for x in (bar.low, bar.high, bar.amount)) or not 0 < bar.low <= bar.high or bar.amount < 0:
        return "invalid_bar", ZERO
    if any(x is not None and (not isfinite(x) or x <= 0) for x in (bar.lower_limit, bar.upper_limit)):
        return "invalid_bar", ZERO
    lo, hi = dec(bar.low), dec(bar.high)
    if ((bar.lower_limit is not None and lo < dec(bar.lower_limit))
            or (bar.upper_limit is not None and hi > dec(bar.upper_limit))):
        return "bar_outside_limits", ZERO
    if bar.shares == 0:
        return ("no_trades" if bar.amount == 0 else "invalid_bar"), ZERO
    vwap = dec(bar.amount) / int(bar.shares)
    if (vwap <= 0 or not lo - CENT <= vwap <= hi + CENT
            or bar.lower_limit is not None and vwap < dec(bar.lower_limit)
            or bar.upper_limit is not None and vwap > dec(bar.upper_limit)):
        return "invalid_bar", ZERO
    return "", vwap


class Replay:
    """One account. Orders carry across sessions until filled or explicitly canceled."""

    def __init__(self, settings: ReplaySettings, *, initial_cash: Decimal | None = None,
                 initial_positions: Mapping[str, int] | None = None):
        self.settings = settings
        if settings.fee_scope not in {"parent", "child"} or type(settings.average_fill_price) is not bool:
            raise ValueError("Invalid fee scope or aggregate-price setting")
        if not settings.half_spread_tick_floor.is_finite() or not 0 <= settings.half_spread_tick_floor <= 5:
            raise ValueError("Invalid spread-floor scenario")
        if not settings.smooth_impact_bps.is_finite() or not 0 <= settings.smooth_impact_bps <= 1000:
            raise ValueError("Invalid continuous participation-impact scenario")
        if (not settings.volatility_impact_coefficient.is_finite() or not 0 <= settings.volatility_impact_coefficient <= 3
                or not 0 < settings.touched_limit_capacity_fraction <= 1):
            raise ValueError("Invalid volatility-impact or queue-capacity scenario")
        self.initial_cash = money(dec(settings.initial_cash if initial_cash is None else initial_cash))
        self.cash = self.initial_cash
        positions = dict(initial_positions or {})
        if self.cash < 0 or any(not k or not isinstance(v, Integral) or v <= 0 for k, v in positions.items()):
            raise ValueError("Expected nonnegative initial cash and positive integer positions")
        self.positions = {k: int(v) for k, v in positions.items()}
        self.available: dict[str, int] = {}
        self.orders: dict[str, Order] = {}
        self.pending: dict[str, int] = {}
        self.fills: list[Fill] = []
        self.events: list[OrderEvent] = []
        self.marks: list[AccountMark] = []
        self.prices: dict[str, Decimal] = {}
        self.action_ids: set[str] = set()
        self.day: date | None = None
        self.phase = "closed"

    def begin(self, day: date, actions: Iterable[Action] = ()) -> None:
        self.settings.fees.validate_day(day)
        if self.phase != "closed" or self.day is not None and day <= self.day:
            raise ValueError("Sessions must open and close in chronological order")
        actions = tuple(actions)
        ids = {a.action_id for a in actions}
        if len(ids) != len(actions) or not all(ids) or ids & self.action_ids:
            raise ValueError("Duplicate corporate-action event")
        positions, cash = self.positions.copy(), self.cash
        changed = set()
        for action in actions:
            if not action.security_id or not isinstance(action.shares_delta, Integral):
                raise ValueError("Invalid verified corporate action")
            code = action.security_id
            new_size = positions.get(code, 0) + int(action.shares_delta)
            if new_size < 0:
                raise ValueError("Corporate action would create a short position")
            positions[code] = new_size
            cash += money(dec(action.cash))
            if action.shares_delta:
                changed.add(code)
        if cash < 0:
            raise ValueError("Corporate action would create negative cash")
        self.day, self.phase, self.cash = day, "orders", cash
        self.positions = {k: v for k, v in positions.items() if v}
        self.available = self.positions.copy()
        self.action_ids.update(ids)
        for code in changed:
            self.prices.pop(code, None)
        for oid in list(self.pending):
            if self.orders[oid].security_id in changed:
                self.cancel(oid, "corporate_action")

    def cancel(self, order_id: str, reason: str = "strategy_cancel") -> None:
        if self.phase != "orders" or order_id not in self.pending:
            raise ValueError("Cancel a live order during the order phase")
        left = self.pending.pop(order_id)
        self.events.append(OrderEvent(self.day, order_id, "cancelled", reason, 0, left))

    def expire_window_orders(self) -> int:
        """Cancel the unfilled window quantity without changing positions or cash."""
        if self.phase != "executed":
            raise ValueError("Expire window orders after execution and before closing")
        quantity = sum(self.pending.values())
        for oid, left in self.pending.items():
            self.events.append(OrderEvent(self.day, oid, "expired", "execution_window_end", 0, left))
        self.pending.clear()
        return quantity

    def submit(self, order: Order) -> None:
        if self.phase != "orders" or not order.order_id or order.order_id in self.orders or not order.security_id:
            raise ValueError("Orders require an open order phase and a unique identifier")
        if (order.submitted_at.tzinfo is not None or order.reference_at.tzinfo is not None
                or order.submitted_at.date() != self.day or order.signal_date >= self.day
                or order.submitted_at.time() >= self.settings.cutoff or order.reference_at > order.submitted_at):
            raise ValueError("Signals, reference quotes and orders must be available before the window")
        if order.side not in {"buy", "sell"} or not isinstance(order.shares, Integral) or order.shares <= 0:
            raise ValueError("Orders require a side and a positive integer share count")
        minimum, step, _ = lot_rules(order.instrument_id)
        holding = self.positions.get(order.security_id, 0)
        odd_liquidation = order.side == "sell" and order.shares == holding
        if not odd_liquidation and (order.shares < minimum or (order.shares - minimum) % step):
            raise ValueError("Order does not meet the board's quantity rule")
        if dec(order.reference_price) <= 0 or order.limit_price is not None and (
                dec(order.limit_price) <= 0 or dec(order.limit_price) % CENT):
            raise ValueError("Invalid order price or limit tick")
        if any(self.orders[oid].security_id == order.security_id and self.orders[oid].side != order.side
               for oid in self.pending):
            raise ValueError("Cancel the opposite live order before changing direction")
        self.orders[order.order_id] = order
        self.pending[order.order_id] = int(order.shares)
        self.events.append(OrderEvent(self.day, order.order_id, "submitted", "", 0, order.shares))

    def _price(self, side: str, quantity: int, base_cap: int, used: int,
               vwap: Decimal, st_discount: Decimal, market_shares: int | None = None,
               daily_volatility: float | None = None, average_daily_amount: float | None = None) -> tuple[Decimal, Decimal, int]:
        overflow = 0
        if self.settings.max_participation is None:
            impact = self.settings.impact_bps_at_cap * dec(sqrt(quantity / base_cap))
        else:
            before = max(0, used - base_cap)
            after = max(0, used + quantity - base_cap)
            overflow = after - before
            scale = max(1, base_cap)
            # Integrate the marginal square-root cost over the quantity above base capacity.
            impact = self.settings.impact_bps_at_cap * dec(
                (after * sqrt(after / scale) - before * sqrt(before / scale)) / quantity
            ) * 2 / 3
        if self.settings.smooth_impact_bps:
            if market_shares is None or market_shares <= 0:
                raise ValueError("Continuous impact requires actual window shares")
            # Integrate k*sqrt(x/V) over the actual used participation interval.
            # This is additive in notional cost when a parent is split; it does
            # not create a free-impact region below the participation cap.
            impact += self.settings.smooth_impact_bps * dec(
                ((used + quantity) ** 1.5 - used ** 1.5)
                / (quantity * sqrt(market_shares))
            ) * 2 / 3
        if self.settings.volatility_impact_coefficient:
            if (daily_volatility is None or average_daily_amount is None
                    or not isfinite(daily_volatility) or not isfinite(average_daily_amount)
                    or daily_volatility <= 0 or average_daily_amount <= 0):
                raise ValueError("Historical volatility/ADV required for impact")
            integrated = ((used + quantity) ** 1.5 - used ** 1.5) / quantity * (2 / 3)
            impact += (BPS * self.settings.volatility_impact_coefficient * dec(daily_volatility)
                       * dec(integrated * sqrt(float(vwap) / average_daily_amount)))
        modeled = self._spread(vwap) + impact + st_discount
        if not modeled:
            return vwap, impact, overflow
        signed = modeled if side == "buy" else -modeled
        if self.settings.average_fill_price:
            # A parent average can be fractional-tick. Round its cash amount, not
            # every share's average, while retaining adverse rounding direction.
            notional = (vwap * (1 + signed / BPS) * quantity).quantize(
                CENT, rounding=ROUND_CEILING if side == "buy" else ROUND_FLOOR)
            return notional / quantity, impact, overflow
        return (vwap * (1 + signed / BPS)).quantize(CENT, rounding=(
            ROUND_CEILING if side == "buy" else ROUND_FLOOR)), impact, overflow

    def _spread(self, vwap: Decimal) -> Decimal:
        return max(self.settings.half_spread_bps, self.settings.half_spread_tick_floor * CENT / vwap * BPS)

    def _fees(self, order: Order, quantity: int, price: Decimal, inventory: int) -> tuple[Fees, int]:
        if self.settings.fee_scope == "parent":
            return self.settings.fees.quote(self.day, order.instrument_id, order.side, money(price * quantity)), 1
        if self.settings.fee_scope != "child":
            raise ValueError("Fee scope must be parent or child")
        if quantity <= lot_rules(order.instrument_id)[2]:
            return self.settings.fees.quote(self.day, order.instrument_id, order.side, money(price * quantity)), 1
        sizes = split_parent_quantity(order.instrument_id, quantity,
                                      closing=order.side == "sell" and quantity == inventory)
        total = int(money(price * quantity) * 100)
        pieces = [divmod(total * q, quantity) for q in sizes]
        cents = [p[0] for p in pieces]
        for i in sorted(range(len(sizes)), key=lambda i: (-pieces[i][1], i))[:total - sum(cents)]:
            cents[i] += 1
        quoted = [self.settings.fees.quote(self.day, order.instrument_id, order.side, Decimal(n).scaleb(-2))
                  for n in cents]
        return Fees(**{name: sum((getattr(f, name) for f in quoted), ZERO)
                       for name in Fees.__dataclass_fields__}), len(sizes)

    def execute(self, bars: Iterable[Bar]) -> tuple[Fill, ...]:
        if self.phase != "orders":
            raise ValueError("Exactly one execution event is allowed per session")
        lookup = {}
        for bar in bars:
            if bar.end != datetime.combine(self.day, self.settings.window_end) or bar.security_id in lookup:
                raise ValueError("Wrong or duplicate execution window")
            lookup[bar.security_id] = bar
        buying_cash, cash = self.cash, self.cash
        positions, available, pending = self.positions.copy(), self.available.copy(), self.pending.copy()
        volume_used: Counter[str] = Counter()
        new_fills, new_events = [], []
        ids = sorted(pending, key=lambda k: (
            self.settings.reuse_sell_cash and self.orders[k].side == "buy", self.orders[k].submitted_at, k,
        ))
        for oid in ids:
            o = self.orders[oid]
            left = pending[oid]
            code = o.security_id
            bar = lookup.get(code)
            reason, vwap = ("missing_bar", ZERO) if bar is None else bar_reference(bar)
            amount: Fill | None = None
            if not reason and bar.instrument_id != o.instrument_id:
                reason = "instrument_changed"
            if not reason and o.side == "buy" and bar.is_st:
                reason = "st_no_buy"
            if not reason and self.settings.volatility_impact_coefficient and (
                    bar.daily_volatility is None or bar.average_daily_amount is None
                    or not isfinite(bar.daily_volatility) or not isfinite(bar.average_daily_amount)
                    or bar.daily_volatility <= 0 or bar.average_daily_amount <= 0):
                reason = "missing_impact_inputs"
            if not reason:
                side = o.side
                is_buy = side == "buy"
                base_cap = int(self.settings.participation * int(bar.shares))
                cap = int((self.settings.max_participation or self.settings.participation) * int(bar.shares))
                touched = ((is_buy and bar.upper_limit is not None and dec(bar.high) >= dec(bar.upper_limit))
                           or (not is_buy and bar.lower_limit is not None and dec(bar.low) <= dec(bar.lower_limit)))
                if touched:
                    cap = int(cap * self.settings.touched_limit_capacity_fraction)
                holding = positions.get(code, 0)
                inventory = available.get(code, 0)
                liquidity = max(0, cap - volume_used[code])
                if ((is_buy and bar.upper_limit is not None and dec(bar.low) >= dec(bar.upper_limit))
                        or (not is_buy and bar.lower_limit is not None and dec(bar.high) <= dec(bar.lower_limit))):
                    reason = "locked_limit"
                else:
                    quantity = min(left, liquidity) if is_buy else min(left, liquidity, inventory)
                    reason = ("t_plus_one_or_inventory" if not is_buy and inventory < min(left, liquidity)
                              else "volume_capacity") if quantity < left else ""
                    parent = self.settings.split_parent_orders
                    if not child_size(o.instrument_id, side, quantity, holding, parent=parent):
                        reason = reason or "lot_size"
                    else:
                        used = volume_used[code]
                        st_discount = self.settings.st_exit_discount_bps if bar.is_st and not is_buy else ZERO

                        def feasible(q: int) -> tuple[bool, str]:
                            # Binary-search probes need not lie on the board's
                            # quantity lattice. Project them before pricing/fees.
                            if self.settings.fee_scope == "child":
                                q = child_size(o.instrument_id, side, q, holding, parent=parent) or min(
                                    lot_rules(o.instrument_id)[0], quantity)
                            price, _, _ = self._price(side, q, base_cap, used, vwap, st_discount, int(bar.shares),
                                                      bar.daily_volatility, bar.average_daily_amount)
                            if (price <= 0 or bar.lower_limit is not None and price < dec(bar.lower_limit)
                                    or bar.upper_limit is not None and price > dec(bar.upper_limit)):
                                return False, "price_band"
                            if o.limit_price is not None and (price > dec(o.limit_price) if is_buy else price < dec(o.limit_price)):
                                return False, "order_limit"
                            if is_buy:
                                notional = money(price * q)
                                fees, _ = self._fees(o, q, price, holding)
                                if notional + fees.total > buying_cash:
                                    return False, "cash"
                            return True, ""

                        quantity = child_size(o.instrument_id, side, quantity, holding, parent=parent)
                        ok, why = feasible(quantity)
                        if not ok:
                            reason = why
                            lo, hi = 0, quantity - 1
                            while lo < hi:
                                mid = (lo + hi + 1) // 2
                                if feasible(mid)[0]:
                                    lo = mid
                                else:
                                    hi = mid - 1
                            quantity = child_size(o.instrument_id, side, lo, holding, parent=parent)
                        if quantity:
                            price, impact, overflow = self._price(side, quantity, base_cap, used, vwap, st_discount, int(bar.shares),
                                                      bar.daily_volatility, bar.average_daily_amount)
                            fees, children = self._fees(o, quantity, price, holding)
                            spread = self._spread(vwap)
                            candidate = Fill(self.day, oid, code, o.instrument_id, side, quantity, price, vwap,
                                             dec(o.reference_price), fees, spread + impact + st_discount,
                                             spread, impact, overflow, st_discount, children)
                            delta = -candidate.notional - fees.total if is_buy else candidate.notional - fees.total
                            if cash + delta < 0 or buying_cash + min(delta, ZERO) < 0:
                                reason = "cash"
                            else:
                                amount = candidate
                                cash += delta
                                buying_cash += delta if self.settings.reuse_sell_cash else min(delta, ZERO)
                                positions[code] = holding + (quantity if is_buy else -quantity)
                                if not is_buy:
                                    available[code] -= quantity
                                volume_used[code] += quantity
                                left -= quantity
                                new_fills.append(candidate)
            if left:
                pending[oid] = left
            else:
                pending.pop(oid)
            new_events.append(OrderEvent(self.day, oid, "filled" if not left else "partial" if amount else "pending",
                                         reason, 0 if amount is None else amount.shares, left))
        self.positions = {k: v for k, v in positions.items() if v}
        self.pending, self.available, self.cash, self.phase = pending, available, cash, "executed"
        self.fills.extend(new_fills)
        self.events.extend(new_events)
        return tuple(new_fills)

    def close(self, marks: Mapping[str, float]) -> AccountMark:
        if self.phase != "executed":
            raise ValueError("Mark the account only after execution")
        observed = {code: dec(price) for code, price in marks.items()}
        if any(price <= 0 for price in observed.values()):
            raise ValueError("Closing marks must be positive")
        prices = {**self.prices, **observed}
        absent = self.positions.keys() - prices.keys()
        if absent:
            raise ValueError(f"No valuation for positions: {sorted(absent)}")
        value = money(sum((prices[code] * size for code, size in self.positions.items()), ZERO))
        mark = AccountMark(self.day, self.cash + value, self.cash, value, tuple(sorted(self.positions.keys() - observed.keys())))
        self.marks.append(mark)
        self.prices, self.phase = prices, "closed"
        return mark


def nav_metrics(marks: Iterable[AccountMark], start: date, initial_nav: Decimal,
                *, periods: int = 252, risk_free: float = 0.0) -> dict[str, float | None]:
    marks = tuple(marks)
    if (not marks or marks[0].day < start or marks[-1].day <= start
            or any(a.day >= b.day for a, b in zip(marks[:-1], marks[1:]))
            or periods <= 0 or not isfinite(risk_free) or risk_free <= -1):
        raise ValueError("Expected chronological daily marks and a valid annualization setting")
    nav = np.array([float(initial_nav), *(float(mark.nav) for mark in marks)])
    if (nav <= 0).any() or not np.isfinite(nav).all():
        raise ValueError("NAV must be finite and positive")
    r = nav[1:] / nav[:-1] - 1 - ((1 + risk_free) ** (1 / periods) - 1)
    deviation = np.std(r, ddof=1) if len(r) > 1 else 0.0
    cagr = (nav[-1] / nav[0]) ** (365.25 / (marks[-1].day - start).days) - 1
    drawdown = -float(np.min(nav / np.maximum.accumulate(nav) - 1))
    return {"sharpe": float(r.mean() * sqrt(periods) / deviation) if deviation > 0 else None,
            "calmar": float(cagr / drawdown) if drawdown > 0 else None, "cagr": float(cagr),
            "max_drawdown": drawdown}
