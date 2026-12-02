"""Attribute a netted parent account's shares, cash and P&L to rolling sleeves."""

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from quant_research.intraday_backtest import ZERO, money


def split_units(total: int, weights: list[int]) -> list[int]:
    """Allocate whole shares or cents by largest remainder, preserving the total."""
    if not total:
        return [0] * len(weights)
    scale = sum(weights)
    if not scale:
        raise ValueError("A nonzero allocation requires eligible recipients")
    pieces = [divmod(total * weight, scale) for weight in weights]
    result = [size for size, _ in pieces]
    order = sorted(range(len(weights)), key=lambda i: (-pieces[i][1], i))
    for i in order[: total - sum(result)]:
        result[i] += 1
    return result


def split_cash(total: Decimal, weights: list[int]) -> list[Decimal]:
    sign = -1 if total < 0 else 1
    return [
        Decimal(sign * n).scaleb(-2)
        for n in split_units(int(abs(total) * 100), weights)
    ]


@dataclass
class Sleeve:
    cash: Decimal
    previous_nav: Decimal
    positions: dict[str, int] = field(default_factory=dict)
    members: list[str] = field(default_factory=list)
    last_target_size: int | None = None
    target_intents: dict[str, int] = field(default_factory=dict)
    intent_signal_date: object | None = None

    def set_intent(self, targets, signal):
        if any(not isinstance(q, int) or q < 0 for q in targets.values()):
            raise ValueError("Target intents must be nonnegative whole shares")
        self.target_intents = {sid: q for sid, q in targets.items() if q}
        self.intent_signal_date = signal

    def retry_targets(self, allowed, risky, *, buy_allowed=None):
        targets = {
            sid: q
            for sid, q in self.target_intents.items()
            if sid in allowed and sid not in risky
        }
        if buy_allowed is not None:
            for sid in list(targets):
                if sid not in buy_allowed and targets[sid] > self.positions.get(sid, 0):
                    targets[sid] = self.positions.get(sid, 0)
        return {sid: q for sid, q in targets.items() if q}

    def update_shares(self, sid: str, delta: int) -> None:
        shares = self.positions.get(sid, 0) + delta
        if shares < 0:
            raise ValueError("Sleeve inventory cannot go short")
        if shares:
            self.positions[sid] = shares
        else:
            self.positions.pop(sid, None)


class SleeveBook:
    def __init__(self, initial_cash: Decimal, count: int):
        self.sleeves = [
            Sleeve(cash, cash) for cash in split_cash(initial_cash, [1] * count)
        ]

    def apply_actions(self, actions) -> None:
        for action in actions:
            sid = action.security_id
            old = [s.positions.get(sid, 0) for s in self.sleeves]
            new = split_units(sum(old) + action.shares_delta, old)
            cash = split_cash(action.cash, old)
            for sleeve, prior, target, payment in zip(
                self.sleeves, old, new, cash, strict=True
            ):
                sleeve.update_shares(sid, target - prior)
                sleeve.cash += payment
                if sid in sleeve.target_intents and sum(old) > 0:
                    sleeve.target_intents[sid] = (
                        sleeve.target_intents[sid]
                        * (sum(old) + action.shares_delta)
                        // sum(old)
                    )

    def intent_source(self, desired, sid, fallback):
        dates = [
            s.intent_signal_date
            for s, target in zip(self.sleeves, desired, strict=True)
            if s.intent_signal_date is not None
            and target.get(sid, 0) != s.positions.get(sid, 0)
        ]
        return min(dates) if dates else fallback

    def net_targets(
        self, desired: list[dict[str, int]], references: dict[str, Decimal]
    ) -> dict[str, int]:
        """Cross opposite sleeve intents at an already visible reference, outside market volume."""
        desired_total = Counter()
        for target in desired:
            desired_total.update(target)
        for sid in sorted(desired_total):
            if sid not in references:
                continue
            change = [
                p.get(sid, 0) - s.positions.get(sid, 0)
                for s, p in zip(self.sleeves, desired, strict=True)
            ]
            buys = [max(0, size) for size in change]
            sells = [max(0, -size) for size in change]
            cross = min(sum(buys), sum(sells))
            if not cross:
                continue
            buy_sizes, sell_sizes = split_units(cross, buys), split_units(cross, sells)
            value = money(references[sid] * cross)
            payments = split_cash(value, buy_sizes)
            receipts = split_cash(value, sell_sizes)
            for i, sleeve in enumerate(self.sleeves):
                sleeve.update_shares(sid, buy_sizes[i] - sell_sizes[i])
                sleeve.cash += receipts[i] - payments[i]
        return dict(desired_total)

    def book_fills(self, fills, desired: list[dict[str, int]]) -> list[Decimal]:
        fees = [ZERO] * len(self.sleeves)
        for fill in fills:
            sid = fill.security_id
            sign = 1 if fill.side == "buy" else -1
            wants = [
                max(0, sign * (p.get(sid, 0) - s.positions.get(sid, 0)))
                for s, p in zip(self.sleeves, desired, strict=True)
            ]
            if fill.shares > sum(wants):
                raise ValueError("Parent fill exceeds sleeve demand")
            sizes = split_units(fill.shares, wants)
            charges = split_cash(fill.fees.total, sizes)
            notionals = split_cash(fill.notional, sizes)
            for i, sleeve in enumerate(self.sleeves):
                sleeve.update_shares(sid, sign * sizes[i])
                sleeve.cash -= sign * notionals[i] + charges[i]
                fees[i] += charges[i]
        return fees

    def close(
        self,
        account,
        mark,
        closed: frozenset[str],
        refreshed: int | None,
        fees: list[Decimal],
    ) -> list[dict]:
        positions = Counter()
        for s in self.sleeves:
            positions.update(s.positions)
        if (
            positions != account.positions
            or sum(s.cash for s in self.sleeves) != mark.cash
        ):
            raise ValueError("Sleeve inventory or cash differs from the parent account")
        # Shared cash is swept only to finance deficits. Record sweeps as capital flows.
        flows = [ZERO] * len(self.sleeves)
        for i, recipient in enumerate(self.sleeves):
            for j, donor in enumerate(self.sleeves):
                if recipient.cash >= 0:
                    break
                if donor.cash > 0:
                    transfer = min(-recipient.cash, donor.cash)
                    recipient.cash += transfer
                    donor.cash -= transfer
                    flows[i] += transfer
                    flows[j] -= transfer
        if any(s.cash < 0 for s in self.sleeves):
            raise ValueError("Account cash cannot finance its sleeves")
        values = [
            money(
                sum(
                    (
                        shares * account.prices[sid]
                        for sid, shares in s.positions.items()
                        if sid not in closed
                    ),
                    ZERO,
                )
            )
            for s in self.sleeves
        ]
        rounding = mark.market_value - sum(values)
        values[max(range(len(values)), key=values.__getitem__)] += rounding
        previous_total = sum(s.previous_nav for s in self.sleeves)
        rows = []
        for i, sleeve in enumerate(self.sleeves):
            nav = values[i] + sleeve.cash
            pnl = nav - sleeve.previous_nav - flows[i]
            rows.append(
                {
                    "trade_date": mark.day,
                    "sleeve": i,
                    "refreshed": i == refreshed,
                    "start_nav": float(sleeve.previous_nav),
                    "end_nav": float(nav),
                    "market_value": float(values[i]),
                    "cash": float(sleeve.cash),
                    "fees": float(fees[i]),
                    "cash_flow": float(flows[i]),
                    "pnl": float(pnl),
                    "return": (
                        float(pnl / sleeve.previous_nav)
                        if sleeve.previous_nav
                        else None
                    ),
                    "account_return_contribution": float(pnl / previous_total),
                    "holdings": len(sleeve.positions),
                }
            )
            if sleeve.intent_signal_date is not None:
                rows[-1].update(
                    intent_signal_date=sleeve.intent_signal_date,
                    intent_target_names=len(sleeve.target_intents),
                    intent_unfilled_buy_shares=sum(
                        max(0, q - sleeve.positions.get(sid, 0))
                        for sid, q in sleeve.target_intents.items()
                    ),
                    intent_unfilled_sell_shares=sum(
                        max(0, q - sleeve.target_intents.get(sid, 0))
                        for sid, q in sleeve.positions.items()
                    ),
                )
            sleeve.previous_nav = nav
        return rows
