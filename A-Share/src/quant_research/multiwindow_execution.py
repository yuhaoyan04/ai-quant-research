"""Chronological resting child-order replay across completed five-minute windows.

This optional API does not change the historical single-window experiment.
No amendments use future bars, no within-window sale proceeds are anticipated,
and a child order's minimum commission is assessed cumulatively once per day.
"""

from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from quant_research.intraday_backtest import Replay, Fees, ZERO, money, lot_rules


@dataclass(frozen=True)
class WindowLedger:
    end: datetime
    cash_before: Decimal
    cash_after: Decimal
    fills: tuple
    pending_shares: int


class MultiWindowReplay(Replay):
    def __init__(self, settings, **kwargs):
        if settings.split_parent_orders:
            raise ValueError("Submit actual child orders within venue quantity caps")
        super().__init__(replace(settings, reuse_sell_cash=False), **kwargs)
        self._daily_child_fees = {}

    def begin(self, day, actions=()):
        super().begin(day, actions)
        self._daily_child_fees = {}

    def submit(self, order):
        if order.shares > lot_rules(order.instrument_id)[2]:
            raise ValueError(
                "Split the parent into explicit child orders before submission"
            )
        super().submit(order)

    def _fees(self, order, quantity, price, inventory):
        notional, paid = self._daily_child_fees.get(order.order_id, (ZERO, Fees()))
        total = self.settings.fees.quote(
            self.day,
            order.instrument_id,
            order.side,
            notional + money(price * quantity),
        )
        return (
            Fees(
                **{
                    k: getattr(total, k) - getattr(paid, k)
                    for k in Fees.__dataclass_fields__
                }
            ),
            1,
        )

    def execute_windows(self, windows, *, expire=True):
        if self.phase != "orders":
            raise ValueError(
                "Start a session and submit orders before replaying windows"
            )
        events = [(end, tuple(bars)) for end, bars in windows]
        if (
            not events
            or any(
                end.date() != self.day or end.tzinfo is not None for end, _ in events
            )
            or any(a[0] >= b[0] for a, b in zip(events[:-1], events[1:]))
        ):
            raise ValueError(
                "Execution windows must be strictly chronological on the session date"
            )
        if (
            events[0][0].time() != self.settings.window_end
            or events[-1][0].time().isoformat() > "15:00:00"
        ):
            raise ValueError("Invalid execution clock")
        if any(bar.end != end for end, bars in events for bar in bars):
            raise ValueError("A bar cannot be used in another window")
        if any(end.time().isoformat() == "15:00:00" for end, _ in events) and any(
            self.orders[oid].limit_price is None for oid in self.pending
        ):
            raise ValueError("A closing-auction window requires a resting limit order")
        if any(
            len({bar.security_id for bar in bars}) != len(bars) for _, bars in events
        ):
            raise ValueError("Duplicate security within an execution window")
        original = self.settings
        ledgers = []
        try:
            for i, (end, bars) in enumerate(events):
                self.settings = replace(
                    original, window_end=end.time(), reuse_sell_cash=False
                )
                if i:
                    self.phase = "orders"
                before = self.cash
                fills = super().execute(bars)
                for fill in fills:
                    notional, paid = self._daily_child_fees.get(
                        fill.order_id, (ZERO, Fees())
                    )
                    self._daily_child_fees[fill.order_id] = (
                        notional + fill.notional,
                        Fees(
                            **{
                                k: getattr(paid, k) + getattr(fill.fees, k)
                                for k in Fees.__dataclass_fields__
                            }
                        ),
                    )
                ledgers.append(
                    WindowLedger(
                        end, before, self.cash, fills, sum(self.pending.values())
                    )
                )
            if expire:
                self.expire_window_orders()
        finally:
            self.settings = original
        return tuple(ledgers)
