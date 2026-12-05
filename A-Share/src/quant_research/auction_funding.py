"""Reserve opening orders using known limits, before any auction outcome.

Same-auction sale proceeds and unused reservations cannot finance other bids.
Covering may use the position's own restricted proceeds/cash collateral; this
is a declared broker-account assumption, separate from historical borrow supply.
"""

from datetime import datetime, time
from .intraday_backtest import Order, child_size, dec, money


def reserve_opening_intents(account, intents, marks):
    """Intents contain only sid/code/kind/quantity/known limit/reference/signal."""
    initial_cash = float(account.cash)
    initial_free = max(0.0, float(account.free_cash(marks)))
    free_left, cash_left = initial_free, initial_cash
    caps = {}
    records = []
    for item in intents:
        sid, code, kind = item["security_id"], item["instrument_id"], item["kind"]
        requested = int(item["quantity"])
        old = account.positions.get(sid, 0)
        upper = item["upper_limit"]
        if kind == "long_sell":
            caps[sid, kind] = requested
            continue
        closing = kind == "cover"
        maximum = (
            min(requested, abs(old), account.available.get(sid, 0))
            if closing
            else requested
        )

        def lot(q):
            return child_size(
                code,
                "sell" if closing else "buy",
                int(q),
                abs(old) if closing else 0,
                parent=True,
            )

        order = Order(
            "opening-funds:" + sid + kind,
            sid,
            code,
            "buy" if kind in {"cover", "long_buy"} else "sell",
            max(1, maximum),
            item["signal"],
            datetime.combine(account.day, time(9, 20)),
            datetime.combine(account.day, time(9, 15)),
            item["reference"],
        )

        def costs(q):
            if q <= 0 or upper is None or upper <= 0:
                return 0.0, 0.0, 0.0
            fee = float(account.pricer._fees(order, q, dec(upper), abs(old))[0].total)
            required = (
                float(money(dec(upper) * q))
                * (account.margin_ratio if kind == "short_open" else 1.0)
                + fee
            )
            own = 0.0
            if closing and old < 0:
                own = (
                    account.restricted.get(sid, 0.0) * q / abs(old)
                    + account.margin_ratio * q * marks[sid]
                )
            return required, max(0.0, required - own), fee

        maximum = lot(maximum) if upper is not None and upper > 0 else 0

        def feasible(q):
            required, free, fee = costs(q)
            return required <= cash_left + 0.000001 and free <= free_left + 0.000001

        if not feasible(maximum):
            lo, hi = 0, maximum
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if feasible(lot(mid)):
                    lo = mid
                else:
                    hi = mid - 1
            maximum = lot(lo)
        required, free, fee = costs(maximum)
        cash_left -= required
        free_left -= free
        assert cash_left >= -0.00001 and free_left >= -0.00001
        caps[sid, kind] = maximum
        records.append(
            dict(
                trade_date=account.day,
                security_id=sid,
                kind=kind,
                requested=requested,
                allowed=maximum,
                known_upper_limit=upper,
                reserved_total_cash=required,
                reserved_free_cash=free,
                reserved_fee=fee,
                initial_cash=initial_cash,
                initial_free_cash=initial_free,
                cash_after_reservation=cash_left,
                free_after_reservation=free_left,
                same_auction_sale_proceeds_used=False,
            )
        )
    return caps, records
