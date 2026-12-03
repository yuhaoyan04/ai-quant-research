"""Matched strict/relaxed/ideal execution for signed, collateralized accounts.

Historical stock-borrow availability is NOT supplied by this model. Fee/collateral
settings are declared sensitivities. Corporate actions retain the existing
pre-close total-return proxy; a delisted short is never erased at zero value.
"""

from dataclasses import replace
from datetime import datetime, time
from math import isfinite
from decimal import Decimal
from quant_research.intraday_backtest import (
    Replay,
    Order,
    dec,
    money,
    child_size,
    ZERO,
    bar_reference,
)


def rounded(value):
    return float(money(dec(value)))


def adjust_intents(targets, action):
    """Keep pending portfolio targets in the same units as the adjusted inventory."""
    factor = rounded(action["old_price"]) / rounded(action["reference_price"])
    sid = action["security_id"]
    for sleeve in targets:
        q = sleeve.get(sid, 0)
        if q:
            new = (1 if q > 0 else -1) * int(abs(q) * factor)
            if new:
                sleeve[sid] = new
            else:
                sleeve.pop(sid)


class DirectionAccount:
    def __init__(
        self,
        settings,
        *,
        capital=1e8,
        borrow_rate=0.0,
        margin_ratio=1.0,
        execution_mode="ideal",
    ):
        if capital <= 0 or borrow_rate < 0 or margin_ratio < 1:
            raise ValueError("Invalid account capital/borrow/margin")
        self.cash = float(capital)
        self.capital = float(capital)
        self.previous_nav = float(capital)
        self.positions = {}
        self.restricted = {}
        self.prices = {}
        self.available = {}
        self.day = None
        if execution_mode not in {"strict", "relaxed", "ideal"}:
            raise ValueError("Unknown execution profile")
        self.borrow_rate, self.margin_ratio = borrow_rate, margin_ratio
        self.execution_mode = execution_mode
        self.strict = execution_mode != "ideal"
        self._prepared_marks = None
        self._prepared_short = 0.0
        self._prepared_locked = 0.0
        self.pricer = Replay(settings)
        self.fills = []
        self.events = []
        self.actions = []
        self.funding = []
        self.borrow_cost = 0.0
        self.previous_day = None
        self.previous_short_value = 0.0
        self.used = {}

    def prepare_marks(self, marks):
        """Cache only intraday valuations; marks must stay unchanged during execution."""
        self._prepared_marks = marks
        self._prepared_short = self.values(marks)[1]
        self._prepared_locked = sum(self.restricted.values())

    def values(self, prices=None):
        marks = self.prices if prices is None else {**self.prices, **prices}
        long = sum(q * marks[sid] for sid, q in self.positions.items() if q > 0)
        short = sum(-q * marks[sid] for sid, q in self.positions.items() if q < 0)
        return long, short

    def free_cash(self, prices=None):
        return (
            self.cash
            - sum(self.restricted.values())
            - self.margin_ratio * self.values(prices)[1]
        )

    def begin(self, day):
        if self.day is not None and day <= self.day:
            raise ValueError("Account dates must increase")
        days = 0 if self.previous_day is None else (day - self.previous_day).days
        self.borrow_cost = rounded(
            self.previous_short_value * self.borrow_rate * days / 365.0
        )
        self.cash = rounded(self.cash - self.borrow_cost)
        if self.cash < 0:
            raise ValueError("Cannot finance accrued borrowing cost")
        self.day = day
        self._prepared_marks = None
        self.pricer.day = day
        self.available = {sid: abs(q) for sid, q in self.positions.items()}
        self.used = {}
        self.funding.append(
            dict(
                trade_date=day,
                calendar_days=days,
                prior_short_value=self.previous_short_value,
                annual_borrow_rate=self.borrow_rate,
                borrow_fee=self.borrow_cost,
                cash_after_borrow=self.cash,
            )
        )

    def apply_action(self, sid, posted):
        q = self.positions.get(sid, 0)
        old = self.prices.get(sid)
        if (
            not q
            or old is None
            or posted <= 0
            or abs(rounded(old) - rounded(posted)) <= 0.005
        ):
            return
        new = (1 if q > 0 else -1) * int(abs(q) * rounded(old) / rounded(posted))
        payment = rounded(q * rounded(old) - new * rounded(posted))
        self.cash = rounded(self.cash + payment)
        if new:
            self.positions[sid] = new
            self.available[sid] = abs(new)
        else:
            self.positions.pop(sid, None)
            self.available.pop(sid, None)
            self.restricted.pop(sid, None)
        self.prices[sid] = rounded(posted)
        self.actions.append(
            dict(
                trade_date=self.day,
                security_id=sid,
                old_shares=q,
                new_shares=new,
                old_price=old,
                reference_price=posted,
                cash_delta=payment,
            )
        )

    def execute(self, sid, code, kind, requested, reference, bar, *, signal, marks):
        if kind not in {"long_sell", "cover", "short_open", "long_buy"}:
            raise ValueError("Unknown signed operation")
        old = self.positions.get(sid, 0)
        is_buy = kind in {"cover", "long_buy"}
        if (kind == "short_open" and old > 0) or (kind == "long_buy" and old < 0):
            self.events.append(
                dict(
                    trade_date=self.day,
                    security_id=sid,
                    kind=kind,
                    reason="opposite_inventory_remaining",
                    requested=requested,
                    filled=0,
                )
            )
            return 0
        reason, base = ("missing_bar", ZERO) if bar is None else bar_reference(bar)
        basis = "observed_tail_vwap"
        if not self.strict:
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
                reason = ""
                base = dec(reference)
                basis = "known_reference"
        if (
            not reason
            and self.strict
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
        if (
            not reason
            and self.strict
            and (
                bar is None
                or bar.daily_volatility is None
                or bar.average_daily_amount is None
                or bar.average_daily_amount <= 0
            )
        ):
            reason = "missing_impact_inputs"
        quantity = int(requested)
        if kind in {"long_sell", "cover"}:
            quantity = min(quantity, self.available.get(sid, 0), abs(old))
        actual_volume = 0 if bar is None else int(bar.shares)
        if self.execution_mode == "strict":
            quantity = min(
                quantity, max(0, int(0.05 * actual_volume) - self.used.get(sid, 0))
            )
        closing = kind in {"long_sell", "cover"}

        def lot(q):
            return child_size(
                code,
                "sell" if closing else "buy",
                int(q),
                abs(old) if closing else 0,
                parent=True,
            )

        quantity = lot(quantity)
        if quantity <= 0:
            reason = reason or (
                "volume_or_t1" if self.strict or closing else "lot_size"
            )
        before_cash = self.cash
        cached = self._prepared_marks is marks
        current_short_value = self._prepared_short if cached else self.values(marks)[1]
        current_locked = (
            self._prepared_locked if cached else sum(self.restricted.values())
        )
        before_free = (
            self.cash - current_locked - self.margin_ratio * current_short_value
        )
        oid = f"{self.day}:{len(self.fills)}:{sid}:{kind}"
        order = Order(
            oid,
            sid,
            code,
            "buy" if is_buy else "sell",
            max(1, quantity),
            signal,
            datetime.combine(self.day, time(14, 49)),
            datetime.combine(self.day, time(14, 45)),
            reference,
        )

        def economics(q):
            impact = ZERO
            spread = ZERO
            if self.strict:
                price, impact, _ = self.pricer._price(
                    order.side,
                    q,
                    max(1, int(0.05 * actual_volume)),
                    self.used.get(sid, 0),
                    base,
                    dec(50) if bar.is_st and kind == "long_sell" else ZERO,
                    max(1, actual_volume),
                    bar.daily_volatility,
                    bar.average_daily_amount,
                )
                spread = self.pricer._spread(base)
            else:
                price = base
            if price <= 0:
                return (
                    price,
                    None,
                    0,
                    0.0,
                    0.0,
                    old,
                    self.cash,
                    self.restricted.get(sid, 0.0),
                    before_free,
                    spread,
                    impact,
                )
            fees, children = self.pricer._fees(order, q, price, abs(old))
            notional = float(money(price * q))
            fee = float(fees.total)
            new = old + (q if is_buy else -q)
            cash = rounded(self.cash + (-notional - fee if is_buy else notional - fee))
            locked = self.restricted.get(sid, 0.0)
            if kind == "short_open":
                locked += notional
            elif kind == "cover":
                locked *= max(0, (-old - q) / (-old))
            short_value = (
                current_short_value
                + max(0, -new) * marks[sid]
                - max(0, -old) * marks[sid]
            )
            total_locked = current_locked - self.restricted.get(sid, 0.0) + locked
            free = cash - total_locked - self.margin_ratio * short_value
            return (
                price,
                fees,
                children,
                notional,
                fee,
                new,
                cash,
                locked,
                free,
                spread,
                impact,
            )

        def feasible(q):
            row = economics(q)
            price = float(row[0])
            cash, free = row[6], row[8]
            if not isfinite(price) or price <= 0:
                return False, "nonpositive_price"
            if self.strict:
                if (
                    bar is None
                    or bar.daily_volatility is None
                    or bar.average_daily_amount is None
                    or bar.average_daily_amount <= 0
                ):
                    return False, "missing_impact_inputs"
                if (
                    bar.lower_limit is not None
                    and price < bar.lower_limit
                    or bar.upper_limit is not None
                    and price > bar.upper_limit
                ):
                    return False, "price_band"
                if (
                    is_buy
                    and price > reference * 1.01
                    or not is_buy
                    and price < reference * 0.99
                ):
                    return False, "price_protection"
                if kind == "short_open" and price < reference:
                    return False, "short_limit_reference_proxy"
            if cash < -0.001:
                return False, "cash"
            if free < (min(before_free, 0.0) if closing else 0.0) - 0.005:
                return False, "cash_margin"
            return True, ""

        if not reason:
            ok, why = feasible(quantity)
            if not ok:
                reason = why
                lo, hi = 0, quantity - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    q = lot(mid)
                    if not q or feasible(q)[0]:
                        lo = mid
                    else:
                        hi = mid - 1
                quantity = lot(lo)
            if quantity:
                (
                    price,
                    fees,
                    children,
                    notional,
                    fee,
                    new,
                    cash,
                    locked,
                    free,
                    spread,
                    impact,
                ) = economics(quantity)
                if cached:
                    self._prepared_short = (
                        current_short_value + (max(0, -new) - max(0, -old)) * marks[sid]
                    )
                    self._prepared_locked = (
                        current_locked - self.restricted.get(sid, 0.0) + locked
                    )
                self.cash = cash
                self.prices.setdefault(sid, marks[sid])
                if new:
                    self.positions[sid] = new
                else:
                    self.positions.pop(sid, None)
                if locked > 0.000001:
                    self.restricted[sid] = locked
                else:
                    self.restricted.pop(sid, None)
                if closing:
                    self.available[sid] -= quantity
                self.used[sid] = self.used.get(sid, 0) + quantity
                self.fills.append(
                    dict(
                        trade_date=self.day,
                        signal_date=signal,
                        security_id=sid,
                        instrument_id=code,
                        kind=kind,
                        side=order.side,
                        shares=quantity,
                        old_shares=old,
                        new_shares=new,
                        fill_price=float(price),
                        base_price=float(base),
                        price_basis=basis,
                        reference_price=reference,
                        window_volume=actual_volume,
                        cumulative_volume=self.used[sid],
                        sigma=None if bar is None else bar.daily_volatility,
                        adv=None if bar is None else bar.average_daily_amount,
                        spread_bps=float(spread),
                        impact_bps=float(impact),
                        fee=fee,
                        commission=float(fees.commission),
                        stamp=float(fees.stamp),
                        transfer=float(fees.transfer),
                        fixed_fee=float(fees.fixed),
                        handling=float(fees.handling_in_commission),
                        regulatory=float(fees.regulatory_in_commission),
                        st_exit_discount_bps=(
                            50.0
                            if self.strict and bar.is_st and kind == "long_sell"
                            else 0.0
                        ),
                        notional=notional,
                        cash_before=before_cash,
                        cash_after=cash,
                        free_cash_before=before_free,
                        free_cash_after=free,
                        locked_after=locked,
                        fee_children=children,
                        slippage=float(
                            (1 if is_buy else -1)
                            * (float(price) - float(base))
                            * quantity
                        ),
                    )
                )
            else:
                quantity = 0
        else:
            quantity = 0
        self.events.append(
            dict(
                trade_date=self.day,
                security_id=sid,
                kind=kind,
                requested=requested,
                filled=quantity,
                reason=reason,
            )
        )
        return quantity

    def close(self, marks, closed=()):
        # A disappeared short liability is carried, not settled profitably at zero.
        for sid, q in self.positions.items():
            p = marks.get(sid, self.prices.get(sid))
            if sid in closed and q > 0:
                p = 0.0
            elif sid in closed and q < 0:
                p = self.prices.get(sid, p)
            if p is None or not isfinite(p) or p < 0 or q < 0 and p == 0:
                raise ValueError("Missing liability mark")
            self.prices[sid] = float(p)
        long, short = self.values()
        nav = self.cash + long - short
        if nav <= 0:
            raise ValueError("Insolvent account; cannot continue a compounded backtest")
        ret = nav / self.previous_nav - 1
        self.previous_nav = nav
        self.previous_day = self.day
        self.previous_short_value = short
        return dict(
            trade_date=self.day,
            nav=nav,
            cash=self.cash,
            long_value=long,
            short_liability=short,
            restricted_proceeds=sum(self.restricted.values()),
            cash_margin=self.margin_ratio * short,
            free_cash=self.free_cash(),
            gross_exposure=(long + short) / nav,
            net_exposure=(long - short) / nav,
            long_weight=long / nav,
            short_weight=short / nav,
            borrow_fee=self.borrow_cost,
            return_=ret,
            holdings=len(self.positions),
            unresolved_closed_shorts=sum(
                q < 0 and sid in closed for sid, q in self.positions.items()
            ),
        )
