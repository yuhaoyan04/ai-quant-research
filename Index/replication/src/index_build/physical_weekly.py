"""Weekly integer-share replay built on the shared A-Share order and entitlement engines."""

from dataclasses import replace
from datetime import datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from index_build.execution_costs import CostModel, cost_aware_scale
from index_build.governance import utc
from quant_research.intraday_backtest import (
    Bar, Order, Replay, ZERO, child_size, dec, load_settings, money, split_parent_quantity,
)
from quant_research.physical_entitlements import PhysicalEntitlements
from quant_research.rights_subscriptions import RightsSubscriptions


CUTOFF = time(9, 15)
SUBMISSION = time(9, 14, 59)
AUCTION_END = time(9, 25)
SHANGHAI = ZoneInfo("Asia/Shanghai")
PARTICIPATION = Decimal(".05")
COST = CostModel(add_exchange_fees=True)


def opening_settings():
    settings = load_settings(slippage="vwap_only")
    return replace(settings, cutoff=CUTOFF, window_end=AUCTION_END, participation=PARTICIPATION,
                   reuse_sell_cash=False, half_spread_bps=dec(COST.half_spread_bp),
                   volatility_impact_coefficient=dec(COST.impact_coefficient) * Decimal("1.5"),
                   average_fill_price=True, split_parent_orders=True, fee_scope="child",
                   fees=replace(settings.fees, broker_net_bps=dec(COST.commission_bp)))


def _claims(book, rights):
    return [(book.events_by_id[key].security_id, shares, book.events_by_id[key].stock_credit_date)
            for key, shares in book.stock_claims.items()] + [
        (rights.issues[key].security_id, shares, rights.issues[key].credit_date)
        for key, shares in rights.stock_claims.items()
    ]


def _ownership(positions, claims, record_events, day):
    eligible = positions.copy()
    record_names = {event.security_id for event in record_events}
    for sid, shares, credit in claims:
        if sid in record_names:
            if credit is None:
                raise ValueError(f"Unknown share credit at an overlapping record date for {sid}")
            if credit <= day:
                eligible[sid] = eligible.get(sid, 0) + shares
    return eligible


def _value(account, book, rights, marks):
    names = set(account.positions) | book.required_marks() | rights.required_marks()
    if not names.issubset(marks) or any(not np.isfinite(marks[s]) or marks[s] <= 0 for s in names):
        raise ValueError(f"Missing verified raw mark for held inventory on {account.day}")
    inventory = sum((dec(marks[s]) * q for s, q in account.positions.items()), ZERO)
    locked = sum((q * dec(marks[s]) for s, q, _ in _claims(book, rights)), ZERO)
    return money(account.cash + inventory + locked + dec(book.cash_value()) + dec(rights.deposit_value()))


def _state_before_orders(states, day):
    deadline = utc(f"{day}T09:14:59+08:00")
    if states.index.has_duplicates or states[["halted", "is_st"]].isna().any(axis=None):
        raise ValueError(f"Invalid or duplicate security state on {day}")
    for row in states.itertuples():
        if (utc(row.known_at) > deadline or not (0 < row.lower_limit <= row.reference <= row.upper_limit)
                or not row.instrument_id.startswith(("sh.", "sz."))):
            raise ValueError(f"Invalid pre-open reference, board or timing for {row.Index} on {day}")
    return states


def _propose(account, goal, passive, states, claims, previous_nav, penalty_bp):
    names = goal.index.union(pd.Index(account.positions)).union(pd.Index([s for s, _, _ in claims]))
    states = states.reindex(names)
    if states["reference"].isna().any():
        raise ValueError(f"Missing trading state or reference for a target or holding on {account.day}")
    goal = goal.reindex(names, fill_value=0.)
    reference = states.reference.to_numpy(dtype=float)
    economic = dict(account.positions)
    for sid, shares, _ in claims:
        economic[sid] = economic.get(sid, 0) + shares
    inventory_value = np.array([economic.get(s, 0) for s in names]) * reference
    scale = 1.
    if passive is not None and penalty_bp is not None:
        benchmark = passive.reindex(names, fill_value=0.).to_numpy()
        available = states.prior_adv.to_numpy(dtype=float)
        vols = states.prior_volatility.to_numpy(dtype=float)
        auction_value = states.prior_auction_shares.to_numpy(dtype=float) * reference
        # Unknown auction history does not masquerade as a forecast from that day's print.
        expected = float(PARTICIPATION) * np.minimum(available, auction_value)
        expected = np.where(np.isfinite(expected) & (expected > 0), expected, 0.)
        scale, _ = cost_aware_scale(benchmark, goal.to_numpy(), inventory_value, float(account.cash),
                                     available, vols, day=account.day, model=COST,
                                     target_penalty_bp=penalty_bp, capacity=expected, shortfall_penalty_bp=12.,
                                     valuation_nav=float(previous_nav))
        goal = benchmark + scale * (goal - benchmark)
    # All quantities and reference prices are defined before the auction trade tape.
    desired = goal * float(previous_nav) / states.reference
    draft = []
    for sid, row in states.iterrows():
        gap = int(desired.at[sid] - economic.get(sid, 0))
        held = account.positions.get(sid, 0)
        side = "buy" if gap > 0 else "sell"
        quantity = abs(gap) if side == "buy" else min(abs(gap), held)
        if quantity and (row.halted or (side == "buy" and row.is_st)):
            continue
        quantity = child_size(row.instrument_id, side, quantity, held, parent=True)
        if quantity:
            draft.append((sid, side, quantity, row))
    return draft, scale


def _submit(account, draft, prev_session):
    """Reserve actual cash at buy limits before the execution window."""
    day = account.day

    def size_orders(fraction):
        chosen, budget = [], ZERO
        for sid, side, requested, state in draft:
            qty = requested
            limit = state.lower_limit
            if side == "buy":
                limit = state.upper_limit
                qty = child_size(state.instrument_id, side, int(requested * fraction), 0, parent=True)
                for piece in split_parent_quantity(state.instrument_id, qty) if qty else ():
                    amount = money(dec(limit) * piece)
                    budget += amount + account.settings.fees.quote(day, state.instrument_id, side, amount).total
            if qty:
                chosen.append((sid, side, qty, state, limit))
        return chosen, budget

    chosen, budget = size_orders(1.)
    if budget > account.cash:
        low, high = 0., 1.
        for _ in range(24):
            mid = (low + high) / 2
            if size_orders(mid)[1] <= account.cash:
                low = mid
            else:
                high = mid
        chosen, _ = size_orders(low)
    for sid, side, qty, state, limit in chosen:
        reference_at = utc(state.known_at).astimezone(SHANGHAI).replace(tzinfo=None)
        account.submit(Order(f"{day}/{sid}", sid, state.instrument_id, side, qty, prev_session,
                             datetime.combine(day, SUBMISSION), reference_at, state.reference, limit))
    desired = sum(money(dec(state.reference) * qty) for _, _, qty, state in draft)
    submitted = sum((money(dec(state.reference) * qty) for _, _, qty, state, _ in chosen), ZERO)
    return desired, submitted


def _bars(day, state, tape, daily, submitted):
    for sid in submitted:
        if sid not in tape.index:
            continue
        auction, quote = tape.loc[sid], state.loc[sid]
        volume = auction.auction_volume_shares
        if (auction.instrument_id != quote.instrument_id or not np.isfinite(volume) or volume < 0 or int(volume) != volume):
            raise ValueError(f"Invalid auction instrument, price or shares for {sid}")
        if volume == 0:
            continue
        price = float(auction.auction_price)
        if (sid not in daily.index or not np.isfinite(price) or price <= 0 or
                not np.isfinite(daily.at[sid, "open"]) or abs(float(daily.at[sid, "open"]) - price) >= .005):
            raise ValueError(f"Opening auction and audited open disagree for {sid}")
        if not np.isfinite(quote.prior_adv) or quote.prior_adv <= 0:
            continue
        shares = min(int(volume), int(quote.prior_adv / price))
        yield Bar(sid, quote.instrument_id, datetime.combine(day, AUCTION_END),
                  shares, shares * price, price, price, True, True, quote.lower_limit, quote.upper_limit,
                  bool(quote.halted), bool(quote.is_st), quote.prior_volatility, quote.prior_adv)


def replay_physical(calendar, targets, marks, preopen, auctions, distributions=(), rights_issues=(),
                    *, capital_cny=1e9, passive=None, penalty_bp=None):
    """Replay one fixed weekly account, returning daily, order, fill and entitlement records."""
    sessions = list(calendar)
    if (len(sessions) < 2 or sorted(set(sessions)) != sessions
            or not targets or not set(targets).issubset(sessions[1:])
            or (penalty_bp is not None and (passive is None or set(passive) != set(targets)))):
        raise ValueError("Need a unique exchange calendar with a prior session and complete target dates")
    for weights in targets.values():
        if weights.index.has_duplicates or not np.isfinite(weights).all() or weights.lt(0).any() or abs(weights.sum() - 1.) > 1e-8:
            raise ValueError("Expected a unique normalized long-only weekly basket")
    account = Replay(opening_settings(), initial_cash=dec(capital_cny))
    book, rights = PhysicalEntitlements(distributions), RightsSubscriptions(rights_issues)
    previous_nav = account.cash
    if previous_nav <= 0:
        raise ValueError("Positive initial capital required")
    result = []
    for previous_session, day in zip(sessions, sessions[1:]):
        account.begin(day)
        dividend_cash, _ = book.begin(day, account.positions)
        account.cash += money(dec(dividend_cash))
        rights_cash, _ = rights.begin(day, account.positions, account.cash)
        account.cash += money(dec(rights_cash))
        account.available = account.positions.copy()  # Includes stock that became sellable before this window.
        daily = marks[day]
        if daily.index.has_duplicates or not {"open", "close", "resolved"}.issubset(daily):
            raise ValueError(f"Invalid daily marks on {day}")
        verified = daily.loc[daily.resolved.eq(True)]
        open_marks, close_marks = verified.open.to_dict(), verified.close.to_dict()
        opening_before = _value(account, book, rights, open_marks)
        scale, desired, submitted = 1., ZERO, ZERO
        bars = ()
        if day in targets:
            states = _state_before_orders(preopen[day], day)
            base = passive[day] if passive is not None else None
            draft, scale = _propose(account, targets[day], base, states, _claims(book, rights), previous_nav, penalty_bp)
            desired, submitted = _submit(account, draft, previous_session)
            pending = [account.orders[oid].security_id for oid in account.pending]
            tape = auctions.get(day, pd.DataFrame())
            if tape.index.has_duplicates or not set(pending).issubset(tape.index):
                raise ValueError(f"Missing auction coverage for submitted orders on {day}")
            bars = _bars(day, states, tape, verified, pending)
        fills = account.execute(bars)
        account.expire_window_orders()
        opening_after = _value(account, book, rights, open_marks)
        fees = sum((f.fees.total for f in fills), ZERO)
        slip = money(sum((f.execution_slippage for f in fills), ZERO))
        if abs(opening_before - opening_after - fees - slip) > Decimal(".02"):
            raise ValueError(f"Opening cash and fill reconciliation failed on {day}")
        account.cash += money(dec(book.settle_eod()))
        nav = _value(account, book, rights, close_marks)
        account.close({sid: close_marks[sid] for sid in account.positions})
        if nav <= 0:
            raise ValueError(f"Invalid closing NAV on {day}")
        claims = _claims(book, rights)
        # Each entitlement book includes its own already-credited securities once.
        rights_claims = [(rights.issues[k].security_id, q, rights.issues[k].credit_date)
                         for k, q in rights.stock_claims.items()]
        book.capture_record(_ownership(account.positions, rights_claims, book.by_record.get(day, ()), day))
        rights.capture_record(_ownership(account.positions, claims, rights.by_record.get(day, ()), day))
        result.append({"trade_date": day, "nav": float(nav), "net_return": float(nav / previous_nav - 1),
                       "overnight_pnl_cny": float(opening_before - previous_nav),
                       "intraday_pnl_cny": float(nav - opening_after),
                       "fees_cny": float(fees), "slippage_cny": float(slip), "cash_cny": float(account.cash),
                       "cash_claim_cny": book.cash_value(), "right_deposit_cny": rights.deposit_value(),
                       "locked_shares": sum(q for _, q, _ in claims),
                       "desired_cny": float(desired), "submitted_cny": float(submitted),
                       "filled_cny_at_open": float(sum((money(f.window_vwap * f.shares) for f in fills), ZERO)),
                       "filled_cny_at_reference": float(sum((money(f.reference_price * f.shares) for f in fills), ZERO)),
                       "tilt_scale": scale, "positions": account.positions.copy()})
        previous_nav = nav
    return pd.DataFrame(result), account, book.entries + rights.entries


def paired_metrics(returns, benchmark):
    if len(returns) < 2 or not np.isfinite(returns).all(axis=None) or returns.le(-1).any(axis=None):
        raise ValueError("Paired returns require a common finite calendar")
    active = returns.sub(returns[benchmark], axis=0)
    relative_log = np.log1p(returns).sub(np.log1p(returns[benchmark]), axis=0)
    tracking = active.std() * np.sqrt(252)
    annual = np.expm1(np.log1p(returns).mean() * 252)
    volatility = returns.std() * np.sqrt(252)
    nav = (1 + returns).cumprod()
    drawdown = (1 - nav / nav.cummax().clip(lower=1)).max()
    result = pd.DataFrame({"sessions": len(returns), "annual_return": annual,
                           "volatility_annual": volatility,
                           "sharpe_rf0": returns.mean() * 252 / volatility.replace(0, np.nan),
                           "max_drawdown": -drawdown, "calmar": annual / drawdown.replace(0, np.nan),
                           "net_excess_annual": np.expm1(relative_log.mean() * 252),
                           "tracking_error_annual": tracking,
                           "active_sharpe": active.mean() * 252 / tracking.replace(0, np.nan)})
    return result.rename_axis("strategy").reset_index()
