"""Experimental 2020–2024 account replay using the frozen close1d scores."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from importlib.metadata import version
import json
from math import isfinite
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy.stats import rankdata

from quant_research.close1d_allocation import (
    choose_breadth,
    read_portfolios,
    retain_diversified,
    retain_ranked,
    target_weights,
    trade_band_target,
)
from quant_research.close1d_sleeves import SleeveBook
from quant_research.close5d_optimizer import (
    CandidateScores,
    optimize_weights,
    read_return_history,
    score_tilt,
    window_liquidity,
)
from quant_research.close5d_risk_controls import (
    market_exposure,
    sectors_at_signal,
    read_stock_gates,
    external_exposures,
)
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.listing_status import (
    DELISTED_VALUATIONS,
    ListingRestrictions,
    mark_delisted_positions,
    read_listing_notices,
    restrictions_at,
)
from quant_research.intraday_backtest import (
    BPS,
    CENT,
    CONFIG as EXECUTION_CONFIG,
    ZERO,
    Action,
    Bar,
    Order,
    Replay,
    child_size,
    dec,
    load_settings,
    money,
    nav_metrics,
)

from stage_close1d_research_replay import (
    DAILY,
    OUTPUT as MARKET,
    load_json,
    write_frame,
)

CONFIG = ROOT / "config/close1d_research_replay.yaml"
OUTPUT = ROOT / "data/processed/a_share_close1d_test_portfolio_replay_v1"
CONTEXT = {}


def good_price(value) -> bool:
    return value is not None and isfinite(value) and value > 0


def reference(row):
    """Price known by cutoff, with its simulated timestamp."""
    if row is None:
        return None
    if good_price(row.decision_quote):
        observed = getattr(row, "decision_time", None)
        at = time.fromisoformat(observed) if isinstance(observed, str) else time(14, 45)
        return dec(row.decision_quote), at
    if good_price(row.pre_close):
        return dec(row.pre_close), time(9, 25)
    return None


def proxy_action(
    day: date, sid: str, shares: int, previous: Decimal, posted: Decimal
) -> Action | None:
    """Reinvest the pre-close adjustment to preserve the preceding position value."""
    previous, posted = money(previous), money(posted)
    if posted <= 0 or previous <= 0 or previous == posted:
        return None
    old_value = previous * shares
    new_shares = int(old_value / posted)
    residual = money(old_value - posted * new_shares)
    return Action(f"{day}:{sid}", sid, residual, new_shares - shares)


def band(row, previous, session_ordinals: dict | None = None):
    code = row.instrument_id
    day = row.trade_date
    first = row.first_trade_date
    if pd.isna(first) or first > day:
        return None
    if (day - first).days < 30:
        if (
            session_ordinals is None
            or first not in session_ordinals
            or day not in session_ordinals
        ):
            return None
        listing_session = session_ordinals[day] - session_ordinals[first]
        growth = code.startswith(("sz.300", "sz.301"))
        five_unlimited = (
            code.startswith(("sh.688", "sh.689"))
            or growth
            and first >= date(2020, 8, 24)
            or not growth
            and code.startswith(("sh.", "sz."))
            and first >= date(2023, 4, 10)
        )
        if (
            five_unlimited
            and listing_session < 5
            or code.startswith("bj.")
            and listing_session == 0
        ):
            return None, None
        if listing_session == 0:
            # Legacy debut bands require an independently verified issue price.
            return None
    if not good_price(row.pre_close):
        return None
    if code.startswith("bj."):
        rate = dec(0.30)
    elif (
        code.startswith(("sh.688", "sh.689"))
        or code.startswith(("sz.300", "sz.301"))
        and day >= date(2020, 8, 24)
    ):
        rate = dec(0.20)
    elif session_ordinals is not None and pd.notna(row.is_st) and row.is_st in (0, 1):
        # The realized session risk flag determines the applicable band. It does not make scores or orders.
        rate = dec(0.05 if row.is_st else 0.10)
    elif (
        previous is not None
        and pd.notna(previous.is_st)
        and pd.notna(row.is_st)
        and previous.is_st == row.is_st
    ):
        rate = dec(0.05 if previous.is_st else 0.10)
    else:
        return None
    posted = money(dec(row.pre_close))
    return max(CENT, min(money(posted * (1 - rate)), posted - CENT)), max(
        money(posted * (1 + rate)), posted + CENT
    )


def observed_bar(
    row,
    previous,
    until: time,
    *,
    halted: bool = False,
    session_ordinals: dict | None = None,
) -> Bar | None:
    if row is None or pd.isna(row.quote_valid):
        return None
    limits = band(row, previous, session_ordinals)
    valid = bool(row.quote_valid and row.trades_valid) and all(
        x is not None and isfinite(x) and x >= 0
        for x in (row.shares, row.amount, row.low, row.high)
    )
    lo, hi = (
        (float(money(dec(v))) for v in (row.low, row.high)) if valid else (0.0, 0.0)
    )
    return Bar(
        row.security_id,
        row.instrument_id,
        datetime.combine(row.trade_date, until),
        int(row.shares) if valid else 0,
        row.amount if valid else 0,
        lo,
        hi,
        valid,
        limits is not None,
        None if limits is None or limits[0] is None else float(limits[0]),
        None if limits is None or limits[1] is None else float(limits[1]),
        halted,
        session_ordinals is not None and pd.notna(row.is_st) and row.is_st == 1,
    )


def security_status_history(
    sessions: list[date], restrictions: dict
) -> tuple[pd.DataFrame, dict]:
    """Record pretrade ST evidence and realized session status in distinct columns."""
    source = load_json(DAILY / "manifest.json")
    columns = ["trade_date", "security_id", "is_st", "trade_status"]
    first, last = sessions[0], sessions[-1]
    pieces = []
    for year in range(first.year - 1, last.year + 1):
        part = f"daily/year={year}/data.parquet"
        path = DAILY / part
        if sha256_file(path) != source["partitions"][part]["sha256"]:
            raise ValueError(f"Changed daily status input: {part}")
        rows = pq.ParquetFile(path).read(columns=columns).to_pandas()
        if year < first.year:
            rows = rows.loc[rows.trade_date.eq(rows.trade_date.max())]
        pieces.append(rows)
    tape = pd.concat(pieces, ignore_index=True)
    prior_day = tape.loc[tape.trade_date.lt(first), "trade_date"].max()
    successors = dict(zip([prior_day, *sessions[:-1]], sessions, strict=True))
    prior = tape[["trade_date", "security_id", "is_st"]].rename(
        columns={"trade_date": "st_source_date", "is_st": "pretrade_is_st"},
    )
    prior["trade_date"] = prior.st_source_date.map(successors)
    prior = prior.loc[prior.trade_date.notna()]
    current = tape.loc[tape.trade_date.between(first, last)].rename(
        columns={"is_st": "session_is_st", "trade_status": "session_trade_status"},
    )
    states = current.merge(
        prior, on=["trade_date", "security_id"], how="outer", validate="one_to_one"
    )
    listing = pd.DataFrame.from_records(
        (
            (day, sid, "delisted" if sid in status.closed else "delisting_announced")
            for day, status in restrictions.items()
            for sid in status.no_buy
        ),
        columns=["trade_date", "security_id", "listing_status"],
    )
    if not listing.empty:
        states = states.merge(
            listing,
            on=["trade_date", "security_id"],
            how="outer",
            validate="one_to_one",
        )
    else:
        states["listing_status"] = None
    states["listing_status"] = states.listing_status.fillna("no_known_restriction")
    for col in ("pretrade_is_st", "session_is_st", "session_trade_status"):
        states[col] = states[col].astype("Int8")
    halted = {
        day: frozenset(group.security_id)
        for day, group in states.loc[states.session_trade_status.eq(0)].groupby(
            "trade_date", sort=False
        )
    }
    return states.sort_values(["trade_date", "security_id"], ignore_index=True), halted


def select_portfolio(
    ordered: tuple[str, ...],
    market: dict,
    previous: dict,
    k: int,
    blocked: frozenset[str] = frozenset(),
    liquid: frozenset[str] | None = None,
    *,
    allow_shortfall: bool = False,
) -> list[str]:
    included = []
    for sid in ordered:
        row = market.get(sid)
        prior = previous.get(sid)
        if (
            sid in blocked
            or liquid is not None
            and sid not in liquid
            or prior is not None
            and pd.notna(prior.is_st)
            and prior.is_st == 1
            or row is not None
            and pd.notna(row.prefix_zero)
            and row.prefix_zero
        ):
            continue
        included.append(sid)
        if len(included) == k:
            break
    if len(included) != k and not allow_shortfall:
        raise ValueError(
            "Candidate prefix insufficient for the configured ranks; expand staging depth"
        )
    return included


def read_liquidity(sessions: list[date], thresholds: set[int]) -> dict:
    """Use the raw trailing amount as observed after the signal session."""
    root = DAILY
    receipt = load_json(root / "manifest.json")
    first, last = sessions[0], sessions[-1]
    blocks = []
    for year in range(first.year, last.year + 1):
        part = f"daily/year={year}/data.parquet"
        path = root / part
        if sha256_file(path) != receipt["partitions"][part]["sha256"]:
            raise ValueError(f"Changed liquidity input: {path}")
        blocks.append(
            pq.ParquetFile(path)
            .read(columns=["trade_date", "security_id", "amount_mean_20d"])
            .to_pandas()
        )
    frame = pd.concat(blocks, ignore_index=True)
    frame = frame.loc[
        frame.trade_date.between(first, last) & np.isfinite(frame.amount_mean_20d)
    ]
    return {
        x: {
            d: frozenset(g.security_id)
            for d, g in frame.loc[frame.amount_mean_20d.ge(x)].groupby(
                "trade_date", sort=False
            )
        }
        for x in thresholds
    }


def make_order(
    r: Replay,
    sid: str,
    row,
    target_shares: int,
    signal: date,
    priority: int,
    guard: Decimal,
) -> Order | None:
    quote = reference(row)
    if quote is None:
        return None
    price, at = quote
    diff = target_shares - r.positions.get(sid, 0)
    if not diff:
        return None
    side = "buy" if diff > 0 else "sell"
    qty = child_size(
        row.instrument_id,
        side,
        abs(diff),
        r.available.get(sid, 0),
        parent=r.settings.split_parent_orders,
    )
    if qty == 0:
        return None
    guard_price = max(CENT, money(price * (1 + (guard if side == "buy" else -guard))))
    return Order(
        f"{r.day}:{int(side == 'buy')}:{priority:05d}:{sid}",
        sid,
        row.instrument_id,
        side,
        qty,
        signal,
        datetime.combine(r.day, r.settings.cutoff) - timedelta(minutes=1),
        datetime.combine(r.day, at),
        float(price),
        float(guard_price),
    )


def sleeve_optimized_weights(
    book,
    refresh,
    account,
    names,
    today,
    status,
    budget,
    nav,
    history,
    signal,
    scores,
    policy,
    liquidity_history=None,
):
    if budget <= 0 or nav <= 0:
        return target_weights(len(names), "equal")
    sleeve = book.sleeves[refresh]
    passive = Counter()
    for i, part in enumerate(book.sleeves):
        if i != refresh:
            passive.update(part.positions)
    passive = {sid: q for sid, q in passive.items() if sid not in status.closed}
    universe = list(dict.fromkeys([*names, *sorted(passive)]))

    def value(sid, shares):
        if not shares:
            return ZERO
        known = reference(today.get(sid))
        return shares * (known[0] if known else account.prices[sid])

    old_weights = np.array(
        [float(value(sid, sleeve.positions.get(sid, 0)) / budget) for sid in names]
    )
    passive_weights = np.array(
        [float(value(sid, passive.get(sid, 0)) / nav) for sid in universe]
    )
    risk = history.covariance(signal, universe)[: len(names), :]
    alpha = scores.select(names, policy.output_transform, policy.transformed_score_bps)
    capacity = (
        liquidity_history.weights(
            signal, names, float(budget), float(account.settings.max_participation)
        )
        if policy.capacity_penalty_bps
        else None
    )
    optimized = optimize_weights(
        alpha,
        float(budget / nav) * policy.risk_aversion * risk[:, : len(names)],
        policy.risk_aversion * (risk @ passive_weights),
        old_weights,
        policy.turnover_penalty_bps / 10_000,
        capacity,
        policy.capacity_penalty_bps / 10_000,
        policy.max_equal_multiple,
        policy.min_equal_multiple,
    )
    return tuple(dec(weight) for weight in optimized)


def planned_members(
    eligible,
    sleeve,
    policy,
    book,
    refresh,
    budget,
    r,
    today,
    signal,
    liquidity_history,
    entrants,
    *,
    nav=None,
    risk_inputs=None,
):
    if policy.stable_capacity_members:
        from quant_research.stable_invested_members import select_members

        return select_members(
            eligible,
            sleeve,
            policy,
            book,
            refresh,
            budget,
            r,
            today,
            signal,
            liquidity_history,
            reference,
            nav=nav,
            risk_inputs=risk_inputs,
        )
    if policy.capacity_aware_members:
        from quant_research.invested_allocation import capacity_members

        return capacity_members(
            eligible,
            sleeve,
            policy,
            book,
            refresh,
            budget,
            r,
            today,
            signal,
            liquidity_history,
            reference,
            nav=nav,
        )
    shared = (
        frozenset(
            sid
            for i, other in enumerate(book.sleeves)
            if i != refresh
            for sid in other.positions
        )
        if policy.overlap_rank_bonus
        else frozenset()
    )
    tail_advantage = None
    if policy.tail_rank_bonus and len(eligible) > 1:
        amount = liquidity_history.amounts(signal, eligible)
        ranks = (rankdata(amount, method="average") - 1) / (len(amount) - 1)
        tail_advantage = dict(
            zip(eligible, ranks * policy.tail_rank_bonus, strict=True)
        )

    def select(size):
        return retain_ranked(
            eligible,
            sleeve.positions,
            size,
            soft_exit=policy.exit_rank if policy.hard_exit_rank is not None else None,
            max_replacements=policy.max_replacements,
            shared_holdings=shared,
            rank_bonus=policy.overlap_rank_bonus,
            tail_advantage=tail_advantage,
        )

    if policy.adaptive_min is None or budget <= 0:
        return policy.top_k, select(policy.top_k), None
    sizes = [
        *range(policy.adaptive_min, policy.top_k, policy.adaptive_step),
        policy.top_k,
    ]
    choices = [(n, select(n)) for n in sizes]
    names = list(dict.fromkeys(sid for _, selected in choices for sid in selected))
    participation = min(
        policy.planning_participation,
        float(r.settings.max_participation or r.settings.participation),
    )
    window = liquidity_history.amounts(signal, names)
    if policy.carry_target_intents:
        estimate = risk_inputs.at(signal, names)
        if estimate["source_date"] > np.datetime64(signal):
            raise ValueError("Future target-intent liquidity estimate")
        window = np.where(window > 0, window, 0.01 * estimate["adv"])
    historical = window * participation * policy.intent_horizon_sessions
    attainable = {}
    for sid, capacity in zip(names, historical, strict=True):
        quote = reference(today.get(sid))
        held = sleeve.positions.get(sid, 0)
        value = float(held * (quote[0] if quote else r.prices[sid])) if held else 0.0
        attainable[sid] = value + (
            capacity if quote and (entrants is None or sid in entrants) else 0
        )
    return choose_breadth(
        choices,
        attainable,
        float(budget),
        policy.adaptive_coverage,
        sleeve.last_target_size,
    )


def rolling_targets(
    book,
    r,
    refresh,
    ranked,
    policy,
    weights,
    today,
    previous,
    status,
    liquid,
    *,
    history=None,
    signal=None,
    scores=None,
    nav=ZERO,
    liquidity_history=None,
    target_exposure=Decimal(1),
    sectors=None,
    retention_liquid=None,
    diagnostics=None,
    portfolio_risk=None,
    market_views=None,
    allocation_engine=None,
):
    """Calculate each sleeve's intent using only prices known at submission."""
    risky = (
        status.no_buy
        | status.closed
        | {sid for sid in r.positions if sid in previous and previous[sid].is_st == 1}
    )
    desired = []
    refs = {}
    for index, sleeve in enumerate(book.sleeves):
        sleeve.members = [sid for sid in sleeve.members if sid not in risky]
        if index != refresh:
            keep = set(sleeve.members) if ranked else sleeve.positions.keys() - risky
            retained = {
                sid: shares for sid, shares in sleeve.positions.items() if sid in keep
            }
            if policy.carry_target_intents and sleeve.intent_signal_date is not None:
                retained = sleeve.retry_targets(
                    keep, risky, buy_allowed=set(ranked[: policy.depth])
                )
                # Unowned ex-action names have no actual entitlement to scale;
                # cancel stale share intentions rather than invent an action.
                for sid in list(retained):
                    row, prior = today.get(sid), previous.get(sid)
                    if (
                        not r.positions.get(sid, 0)
                        and row is not None
                        and prior is not None
                        and good_price(row.pre_close)
                        and good_price(prior.close)
                        and abs(dec(row.pre_close) - dec(prior.close)) > CENT
                    ):
                        retained.pop(sid)
                refs.update(
                    {
                        sid: reference(today.get(sid))[0]
                        for sid in retained
                        if reference(today.get(sid))
                    }
                )
            if policy.daily_risk_overlay:
                prices = {
                    sid: (
                        reference(today.get(sid))[0]
                        if reference(today.get(sid))
                        else r.prices[sid]
                    )
                    for sid in sleeve.positions
                    if sid not in status.closed
                }
                value = sum(
                    (
                        shares * prices.get(sid, ZERO)
                        for sid, shares in sleeve.positions.items()
                    ),
                    ZERO,
                )
                allowed = (sleeve.cash + value) * target_exposure
                if value > allowed + (sleeve.cash + value) * Decimal("0.05"):
                    scale = allowed / value
                    retained = {
                        sid: (
                            int(shares * scale) if reference(today.get(sid)) else shares
                        )
                        for sid, shares in retained.items()
                    }
                    refs.update(
                        {
                            sid: reference(today.get(sid))[0]
                            for sid in retained
                            if reference(today.get(sid))
                        }
                    )
            desired.append(retained)
            continue
        budget = sleeve.cash
        for sid, shares in sleeve.positions.items():
            if sid in status.closed:
                continue
            quote = reference(today.get(sid))
            price = quote[0] if quote else r.prices[sid]
            budget += shares * price
        allowed = liquid
        if retention_liquid is not None:
            allowed = liquid | (retention_liquid & sleeve.positions.keys())
        eligible = select_portfolio(
            ranked,
            today,
            previous,
            policy.depth,
            risky,
            allowed,
            allow_shortfall=retention_liquid is not None or liquid is not None,
        )
        full_sleeve_budget = budget
        budget *= target_exposure
        expected = None
        if policy.sector_limit is None:
            slots, sleeve.members, expected = planned_members(
                eligible,
                sleeve,
                policy,
                book,
                refresh,
                budget,
                r,
                today,
                signal,
                liquidity_history,
                liquid if retention_liquid is not None else None,
                nav=nav,
                risk_inputs=portfolio_risk,
            )
            sleeve.last_target_size = slots
            if policy.adaptive_min is not None:
                weights = target_weights(slots, "equal")
            weights = weights[: len(sleeve.members)]
        else:
            sleeve.members = retain_diversified(
                eligible, sleeve.positions, policy.top_k, sectors, policy.sector_limit
            )
            # Preserve the per-slot weight. Positions blocked by sector caps leave cash.
            weights = weights[: len(sleeve.members)]
        if policy.weighting == "joint_cash_qp":
            budget = full_sleeve_budget
        if scores is not None:
            if policy.weighting == "score_tilt":
                alpha = scores.select(
                    sleeve.members,
                    policy.output_transform,
                    policy.transformed_score_bps,
                )
                weights = tuple(dec(weight) for weight in score_tilt(alpha))
            elif policy.weighting in {"positive_raw", "softmax_raw"}:
                from quant_research.multifold_protocol import direct_weights

                alpha = scores.select(
                    sleeve.members, "raw", policy.transformed_score_bps
                )
                invested = float(sum(weights))
                mode = "positive" if policy.weighting == "positive_raw" else "softmax"
                weights = tuple(
                    dec(weight * invested) for weight in direct_weights(alpha, mode)
                )
            elif policy.weighting in {"stock_cash_qp", "joint_cash_qp"}:
                from quant_research.portfolio_allocation_v34 import allocation

                allocate = (
                    allocation if allocation_engine is None else allocation_engine
                )
                weights, qp_audit = allocate(
                    book,
                    refresh,
                    r,
                    sleeve.members,
                    today,
                    nav,
                    budget,
                    history,
                    signal,
                    scores,
                    policy,
                    liquidity_history,
                    portfolio_risk,
                    market_views,
                    reference,
                    status.closed,
                )
                if diagnostics is not None:
                    diagnostics.update(qp_audit)
            elif policy.weighting in {"rank_alpha_tilt", "zscore_alpha_tilt"}:
                pass  # Apply a bounded pure-prediction tilt after the usual risk weights.
            else:
                weights = sleeve_optimized_weights(
                    book,
                    refresh,
                    r,
                    sleeve.members,
                    today,
                    status,
                    budget,
                    nav,
                    history,
                    signal,
                    scores,
                    policy,
                    liquidity_history,
                )
        if policy.volatility_weight_power:
            from quant_research.close5d_optimizer import inverse_volatility_weights

            weights = tuple(
                dec(w)
                for w in inverse_volatility_weights(
                    history,
                    signal,
                    sleeve.members,
                    policy.volatility_weight_power,
                    float(sum(weights)),
                )
            )
        if policy.weighting in {"rank_alpha_tilt", "zscore_alpha_tilt"}:
            from quant_research.market_allocation import score_tilt_weights

            alpha = scores.select(sleeve.members, "raw", policy.transformed_score_bps)
            mode = "rank" if policy.weighting == "rank_alpha_tilt" else "zscore"
            weights = tuple(dec(w) for w in score_tilt_weights(weights, alpha, mode))
        if diagnostics is not None:
            diagnostics.update(
                sleeve_target_names=len(sleeve.members), expected_attainment=expected
            )
        targets = {}
        band = (
            policy.risk_off_band
            if target_exposure < 1 and policy.risk_off_band is not None
            else policy.weight_band
        )
        for sid, weight in zip(sleeve.members, weights, strict=True):
            quote = reference(today.get(sid))
            held = sleeve.positions.get(sid, 0)
            shares = held
            if quote:
                refs[sid] = quote[0]
                target = int(budget * weight / quote[0])
                shares = trade_band_target(
                    held, target, dec(band), policy.trade_to_band_edge
                )
                if retention_liquid is not None and sid not in liquid:
                    shares = min(shares, held)
            if shares:
                targets[sid] = shares
        desired.append(targets)
    if policy.max_account_name_weight is not None:
        from quant_research.close1d_allocation import cap_account_targets

        for sid in set().union(*(p.keys() for p in desired)):
            quote = reference(today.get(sid))
            if quote:
                refs[sid] = quote[0]
        desired, cap_diagnostics = cap_account_targets(
            desired, r.positions, refs, nav, dec(policy.max_account_name_weight)
        )
        if diagnostics is not None:
            diagnostics.update(cap_diagnostics)
    if policy.carry_target_intents:
        for index, sleeve in enumerate(book.sleeves):
            if index == refresh:
                sleeve.set_intent(desired[index], signal)
            elif sleeve.intent_signal_date is not None:
                sleeve.set_intent(desired[index], sleeve.intent_signal_date)
    return desired, book.net_targets(desired, refs)


def run_one(strategy: str) -> tuple[str, dict]:
    ctx = CONTEXT
    config, market, sessions = ctx["config"], ctx["market"], ctx["sessions"]
    policy = ctx.get("portfolios", {}).get(strategy)
    signal_book = ctx["targets"][policy.source if policy else strategy]
    destination = ctx["output"] / strategy
    destination.mkdir(parents=True, exist_ok=True)
    fee_source = (
        {"path": ctx["execution_config"]}
        if ctx.get("execution_config") is not None
        else {}
    )
    settings = load_settings(
        **fee_source,
        participation=config["execution"]["participation"],
        slippage=config["execution"]["slippage"],
        fee_mode=config["execution"]["fees"],
    )
    settings = replace(
        settings,
        st_exit_discount_bps=dec(config["execution"].get("st_exit_discount_bps", 0)),
    )
    if policy is not None and policy.initial_cash_cny is not None:
        settings = replace(
            settings,
            initial_cash=money(dec(policy.initial_cash_cny)),
            split_parent_orders=True,
        )
    if policy is not None and policy.max_participation is not None:
        settings = replace(settings, max_participation=dec(policy.max_participation))
    if policy is not None and policy.morning_window:
        settings = replace(settings, cutoff=time(9, 40), window_end=time(9, 45))
    if policy is not None and policy.slippage_multiplier != 1:
        settings = replace(
            settings,
            half_spread_bps=settings.half_spread_bps * dec(policy.slippage_multiplier),
            impact_bps_at_cap=settings.impact_bps_at_cap
            * dec(policy.slippage_multiplier),
        )
    if policy is not None and policy.without_costs:
        settings = replace(
            settings,
            half_spread_bps=ZERO,
            impact_bps_at_cap=ZERO,
            st_exit_discount_bps=ZERO,
            fees=replace(settings.fees, fixed_round_trip_bps=ZERO),
        )
    if policy is not None:
        settings = replace(
            settings,
            average_fill_price=policy.average_fill_price,
            fee_scope=policy.fee_scope,
            half_spread_tick_floor=dec(policy.half_spread_tick_floor),
            smooth_impact_bps=(
                ZERO if policy.without_costs else dec(policy.smooth_impact_bps)
            ),
            volatility_impact_coefficient=(
                ZERO
                if policy.without_costs
                else dec(policy.volatility_impact_coefficient)
            ),
            touched_limit_capacity_fraction=dec(policy.touched_limit_capacity_fraction),
            reuse_sell_cash=(
                settings.reuse_sell_cash
                if policy.execution_cash_mode == "legacy"
                else policy.execution_cash_mode == "sell_first"
            ),
        )
    minimum_age = ctx.get("minimum_listing_age_days", 0)
    session_ordinals = ctx.get("session_ordinals")
    allocation = config["allocation"]
    k, weight, guard = (
        allocation["top_k"],
        dec(allocation["target_weight"]),
        dec(allocation["price_protection_bps"]) / BPS,
    )
    if policy is None:
        depth, weights, interval, band_width, liquidity = (
            k,
            (weight,) * k,
            1,
            ZERO,
            None,
        )
    else:
        k, depth, weights = (
            policy.top_k,
            policy.depth,
            target_weights(policy.top_k, policy.weighting),
        )
        interval, band_width = policy.rebalance_every, dec(policy.weight_band)
        liquidity = ctx.get("liquidity", {}).get(policy.minimum_amount_20d)
    retention_liquidity = (
        ctx.get("liquidity", {}).get(policy.retain_amount_20d) if policy else None
    )
    offset = policy.rebalance_offset if policy is not None else 0
    rebalance = set(sorted(signal_book)[offset::interval])
    active = []
    r = Replay(settings)
    sleeve_count = policy.sleeves if policy is not None else 1
    sleeve_book = SleeveBook(r.initial_cash, sleeve_count) if sleeve_count > 1 else None
    rotations = {day: i % sleeve_count for i, day in enumerate(sorted(signal_book))}
    score_book = ctx.get("optimization_scores", {}).get(strategy)
    exposure = ctx.get("exposures", {}).get(policy.exposure_mode) if policy else None
    sleeve_rows = []
    daily, positions, trades, actions_log, orders_log = [], [], [], [], []
    lifecycle_rows = []
    cumulative_order_fills = Counter()
    marks = []
    valuation = ctx.get("delisted_valuation", "carry_last")
    halted = ctx.get("halted", {})
    stats = Counter()
    previous = {}
    official_basis = {}
    prev_mark = r.initial_cash
    reasons = Counter()

    for d in sessions:
        event_begin = len(r.events)
        today = market[d]
        status = ctx.get("restrictions", {}).get(d, ListingRestrictions())
        actions = []
        for sid, shares in r.positions.items():
            if sid in status.closed:
                continue
            row = today.get(sid)
            if row is None or not good_price(row.pre_close):
                stats["held_missing_open_reference"] += 1
                continue
            basis = official_basis.get(sid)
            if basis is None:
                stats["held_missing_official_basis"] += 1
                continue
            action = proxy_action(d, sid, shares, basis, dec(row.pre_close))
            if action:
                actions.append(action)
                actions_log.append(
                    {
                        "trade_date": d,
                        "security_id": sid,
                        "old_shares": shares,
                        "shares_delta": action.shares_delta,
                        "cash_proxy": float(action.cash),
                        "prior_mark": float(basis),
                        "open_reference": float(row.pre_close),
                    }
                )
        opening_cash = r.cash + sum((a.cash for a in actions), ZERO)
        r.begin(d, actions)
        if sleeve_book is not None:
            sleeve_book.apply_actions(actions)
        for order_id in tuple(r.pending):
            r.cancel(
                order_id,
                "superseded_by_daily_target" if d in signal_book else "no_new_signal",
            )
        pre_positions = r.positions.copy()
        planned_exit, priced_targets = set(), []
        chosen = []
        orders = []
        nav_before = r.cash
        for sid, shares in pre_positions.items():
            if sid in status.closed:
                continue
            row = today.get(sid)
            q = reference(row)
            if q:
                mark_price = q[0]
            else:
                mark_price = r.prices.get(sid)
            if mark_price is None:
                raise ValueError(f"Missing pretrade mark for {sid} on {d}")
            nav_before += shares * mark_price
        refreshed = None
        target_exposure = None
        allocation_diagnostics = {
            "sleeve_target_names": None,
            "expected_attainment": None,
        }
        desired_sleeves = []
        if sleeve_book is not None:
            signal, ranked = (
                signal_book.get(d, (prev_session, ()))
                if previous
                else signal_book.get(d, (d, ()))
            )
            refreshed = rotations.get(d)
            if refreshed is not None and (signal >= d or not ranked):
                raise ValueError("Signals must precede the rolling refresh")
            target_exposure = (
                float(exposure[signal])
                if refreshed is not None and exposure is not None
                else 1.0
            )
            buy_liquid = (
                liquidity.get(signal, frozenset()) if liquidity is not None else None
            )
            keep_liquid = (
                retention_liquidity.get(signal, frozenset())
                if retention_liquidity is not None
                else None
            )
            if policy.entry_gate:
                buy_gate = ctx["stock_gates"][policy.entry_gate].get(
                    signal, frozenset()
                )
                keep_gate = ctx["stock_gates"][policy.retention_gate].get(
                    signal, frozenset()
                )
                buy_liquid = buy_gate if buy_liquid is None else buy_liquid & buy_gate
                keep_base = (
                    keep_liquid
                    if keep_liquid is not None
                    else (
                        liquidity.get(signal, frozenset())
                        if liquidity is not None
                        else keep_gate
                    )
                )
                keep_liquid = keep_base & keep_gate
            desired_sleeves, targets_total = rolling_targets(
                sleeve_book,
                r,
                refreshed,
                ranked,
                policy,
                weights,
                today,
                previous,
                status,
                buy_liquid,
                history=ctx.get("return_history"),
                signal=signal,
                scores=score_book.get(d) if score_book else None,
                nav=nav_before,
                liquidity_history=ctx.get("liquidity_history"),
                target_exposure=dec(target_exposure),
                sectors=ctx.get("sectors", {}).get(signal, {}),
                retention_liquid=keep_liquid,
                diagnostics=allocation_diagnostics,
                portfolio_risk=ctx.get("portfolio_risk"),
                market_views=ctx.get("market_return_views"),
                allocation_engine=ctx.get("allocation_engines", {}).get(strategy),
            )
            if policy.weighting == "joint_cash_qp":
                allocation_diagnostics["planning_market_exposure"] = target_exposure
                target_exposure = allocation_diagnostics.get(
                    "qp_exposure", target_exposure
                )
            chosen = list(
                dict.fromkeys(sid for s in sleeve_book.sleeves for sid in s.members)
            )
            priority = (
                sleeve_book.sleeves[refreshed].members if refreshed is not None else []
            )
            ordered = dict.fromkeys(
                [*priority, *sorted(targets_total.keys() | pre_positions.keys())]
            )
            for i, sid in enumerate(ordered):
                if sid in status.closed:
                    continue
                target = targets_total.get(sid, 0)
                row = today.get(sid)
                if sid in chosen and reference(row):
                    priced_targets.append((sid, target))
                order_signal = (
                    sleeve_book.intent_source(desired_sleeves, sid, signal)
                    if policy.carry_target_intents
                    else signal
                )
                order = make_order(r, sid, row, target, order_signal, i, guard)
                if order:
                    orders.append(order)
                elif target > pre_positions.get(sid, 0) and reference(row):
                    stats["below_buy_lot"] += 1
        elif d in signal_book:
            signal, ranked = signal_book[d]
            if signal >= d or not ranked:
                raise ValueError("Signals must precede execution")
            if d in rebalance:
                selected = select_portfolio(
                    ranked,
                    today,
                    previous,
                    depth,
                    status.no_buy,
                    (
                        liquidity.get(signal, frozenset())
                        if liquidity is not None
                        else None
                    ),
                )
                active = (
                    retain_ranked(selected, pre_positions, k) if depth > k else selected
                )
                for i, (sid, w) in enumerate(zip(active, weights, strict=True)):
                    row = today.get(sid)
                    q = reference(row)
                    if q is None:
                        stats["unpriced_target"] += 1
                        continue
                    target = child_size(
                        row.instrument_id,
                        "buy",
                        int(nav_before * w / q[0]),
                        0,
                        parent=settings.split_parent_orders,
                    )
                    if not target and sid not in pre_positions:
                        stats["below_buy_lot"] += 1
                    held = pre_positions.get(sid, 0)
                    if abs(held - target) <= target * band_width:
                        target = held
                    priced_targets.append((sid, target))
                    order = make_order(r, sid, row, target, signal, i, guard)
                    if order:
                        orders.append(order)
            else:
                # Membership is held between scheduled refreshes. Risk exits remain daily.
                active = [
                    sid
                    for sid in active
                    if sid not in status.no_buy
                    and (sid not in previous or previous[sid].is_st != 1)
                ]
            chosen = active
            planned_exit = pre_positions.keys() - set(chosen)
        elif previous:
            signal = prev_session
            planned_exit = pre_positions.keys() & status.no_buy
            if settings.max_participation is not None:
                planned_exit.update(
                    sid
                    for sid in pre_positions
                    if sid in previous and previous[sid].is_st == 1
                )
        if planned_exit:
            for i, sid in enumerate(sorted(planned_exit - status.closed)):
                order = make_order(r, sid, today.get(sid), 0, signal, i, guard)
                if order:
                    orders.append(order)
                else:
                    stats["unpriced_exit"] += 1

        for order in orders:
            if (
                order.security_id in status.closed
                or order.side == "buy"
                and order.security_id in status.no_buy
            ):
                raise ValueError("Listing restriction breached")
            if minimum_age and order.side == "buy":
                first = today[order.security_id].first_trade_date
                if (
                    pd.isna(first)
                    or (d - first).days < minimum_age
                    or first > order.signal_date
                ):
                    raise ValueError("Screened buy violates the listing-age policy")
            r.submit(order)
        start = len(r.events)
        day_halts = halted.get(d, frozenset())
        bars = {
            o.security_id: b
            for o in orders
            if (
                b := observed_bar(
                    today.get(o.security_id),
                    previous.get(o.security_id),
                    settings.window_end,
                    halted=o.security_id in day_halts,
                    session_ordinals=session_ordinals,
                )
            )
            is not None
        }
        if settings.volatility_impact_coefficient and bars:
            estimates = ctx["portfolio_risk"].at(signal, list(bars))
            for j, sid in enumerate(bars):
                bars[sid] = replace(
                    bars[sid],
                    daily_volatility=estimates["sigma"][j],
                    average_daily_amount=estimates["adv"][j],
                )
        fills = r.execute(bars.values())
        execution_events = tuple(r.events[start:])
        residual_shares = sum(r.pending.values())
        expired_shares = (
            r.expire_window_orders()
            if policy is not None and policy.expire_window_orders
            else 0
        )
        expected = pre_positions.copy()
        fee = sum((f.fees.total for f in fills), ZERO)
        buy = sum((f.notional for f in fills if f.side == "buy"), ZERO)
        sell = sum((f.notional for f in fills if f.side == "sell"), ZERO)
        if r.cash != opening_cash + sell - buy - fee or r.cash < 0:
            raise ValueError("Cash reconciliation failed")
        for f in fills:
            expected[f.security_id] = expected.get(f.security_id, 0) + (
                f.shares if f.side == "buy" else -f.shares
            )
            trades.append(
                {
                    "trade_date": d,
                    "security_id": f.security_id,
                    "instrument_id": f.instrument_id,
                    "order_id": f.order_id,
                    "side": f.side,
                    "filled_shares": f.shares,
                    "fill_price": float(f.price),
                    "window_vwap": float(f.window_vwap),
                    "window_market_shares": bars[f.security_id].shares,
                    "overflow_shares": f.overflow_shares,
                    "modeled_bps": float(f.modeled_bps),
                    "half_spread_bps": float(f.half_spread_bps),
                    "market_impact_bps": float(f.impact_bps),
                    "session_is_st": bars[f.security_id].is_st,
                    "fee_child_count": f.fee_child_count,
                    "st_exit_discount_bps": float(f.st_exit_discount_bps),
                    "notional": float(f.notional),
                    "fees": float(f.fees.total),
                    "commission": float(f.fees.commission),
                    "stamp_tax": float(f.fees.stamp),
                    "transfer_fee": float(f.fees.transfer),
                    "fixed_fee": float(f.fees.fixed),
                    "handling_in_commission": float(f.fees.handling_in_commission),
                    "regulatory_in_commission": float(f.fees.regulatory_in_commission),
                    "historical_daily_volatility": bars[f.security_id].daily_volatility,
                    "historical_daily_adv": bars[f.security_id].average_daily_amount,
                    "market_move": float(f.market_move),
                    "modeled_slippage": float(f.execution_slippage),
                }
            )
        if r.positions != {s: q for s, q in expected.items() if q}:
            raise ValueError("Position reconciliation failed")
        quote_for_mark = {}
        next_basis = {}
        day_fills = {f.security_id: f for f in fills}
        for sid in r.positions:
            if sid in status.closed:
                if sid in official_basis:
                    next_basis[sid] = official_basis[sid]
                continue
            row = today.get(sid)
            if row is not None and bool(row.observed_trade) and good_price(row.close):
                quote_for_mark[sid] = row.close
                next_basis[sid] = dec(row.close)
            elif sid in day_fills:
                quote_for_mark[sid] = float(day_fills[sid].window_vwap)
                stats["minute_mark_fallback"] += 1
                if row is not None and good_price(row.pre_close):
                    next_basis[sid] = dec(row.pre_close)
            elif row is not None and good_price(row.pre_close):
                # On a no-trade day the official ex-rights reference is known.
                quote_for_mark[sid] = row.pre_close
                next_basis[sid] = dec(row.pre_close)
                stats["open_reference_mark_fallback"] += 1
            elif sid in official_basis:
                next_basis[sid] = official_basis[sid]
        last_price_mark = r.close(quote_for_mark)
        mark, closed_value = mark_delisted_positions(
            last_price_mark, r.positions, r.prices, status, valuation
        )
        if sleeve_book is not None:
            attributed_fees = sleeve_book.book_fills(fills, desired_sleeves)
            sleeve_rows.extend(
                sleeve_book.close(
                    r,
                    mark,
                    status.closed if valuation == "zero" else frozenset(),
                    refreshed,
                    attributed_fees,
                )
            )
        marks.append(mark)
        if mark.nav <= 0:
            raise ValueError(f"Nonpositive marked NAV on {d}")
        orders_by_id = {o.order_id: o for o in orders}
        for e in execution_events:
            o = orders_by_id[e.order_id]
            if o.shares != e.filled + e.remaining:
                raise ValueError(f"Order reconciliation failed: {e.order_id}")
            if e.reason:
                reasons[e.reason] += 1
            orders_log.append(
                {
                    "trade_date": d,
                    "signal_date": o.signal_date,
                    "security_id": o.security_id,
                    "order_id": o.order_id,
                    "side": o.side,
                    "reference_price": o.reference_price,
                    "reference_at": o.reference_at,
                    "submitted_at": o.submitted_at,
                    "limit_price": o.limit_price,
                    "status": e.status,
                    "reason": e.reason,
                    "requested_shares": o.shares,
                    "filled_shares": e.filled,
                    "remaining_shares": e.remaining,
                }
            )
        filled_shares = sum(f.shares for f in fills)
        desired_shares = sum(o.shares for o in orders)
        if desired_shares != filled_shares + residual_shares:
            raise ValueError("Unfilled-order reconciliation failed")
        for event in r.events[event_begin:]:
            original_order = r.orders[event.order_id]
            cumulative_order_fills[event.order_id] += event.filled
            if (
                cumulative_order_fills[event.order_id] + event.remaining
                != original_order.shares
            ):
                raise ValueError("Lifecycle quantities do not reconcile")
            lifecycle_rows.append(
                {
                    "trade_date": d,
                    "order_id": event.order_id,
                    "security_id": original_order.security_id,
                    "side": original_order.side,
                    "status": event.status,
                    "reason": event.reason,
                    "event_filled_shares": event.filled,
                    "cumulative_filled_shares": cumulative_order_fills[event.order_id],
                    "remaining_shares": event.remaining,
                    "requested_shares": original_order.shares,
                    "active_after_event": event.status
                    not in {"filled", "cancelled", "expired"},
                }
            )
        stocks = set(sid for sid, _ in priced_targets)
        target_value = sum(
            (r.positions[sid] * r.prices[sid] for sid in chosen if sid in r.positions),
            ZERO,
        )
        stale_value = sum(
            (r.positions[s] * r.prices[s] for s in mark.stale_positions), ZERO
        )
        closed_holds = r.positions.keys() & status.closed
        adjustment = last_price_mark.nav - mark.nav
        daily.append(
            {
                "trade_date": d,
                "strategy": strategy,
                "nav": float(mark.nav),
                "cash": float(mark.cash),
                "n_holdings": len(r.positions),
                "return": float(mark.nav / prev_mark - 1),
                "n_targets": len(stocks),
                "n_orders": len(orders),
                "n_fills": len(fills),
                "portfolio_refresh": d in rebalance,
                "target_weight_realized": (
                    float(target_value / mark.nav) if chosen else None
                ),
                "orders_fully_filled": sum(
                    e.remaining == 0 and e.status == "filled" for e in execution_events
                ),
                "overflow_shares": sum(f.overflow_shares for f in fills),
                "requested_shares": desired_shares,
                "filled_shares": filled_shares,
                "pending_shares": sum(r.pending.values()),
                "unfilled_window_shares": residual_shares,
                "expired_shares": expired_shares,
                "buying_cash_before_window": float(opening_cash),
                "buy_notional": float(buy),
                "target_stock_fraction": target_exposure,
                **allocation_diagnostics,
                "sell_notional": float(sell),
                "fees": float(fee),
                "turnover": float((buy + sell) / nav_before) if nav_before else 0.0,
                "modeled_slippage": float(
                    sum((f.execution_slippage for f in fills), ZERO)
                ),
                "stale_value": float(stale_value - adjustment),
                "stale_positions": len(mark.stale_positions),
                "delisted_value": float(closed_value - adjustment),
                "delisted_positions": len(closed_holds),
                "delisted_last_market_value": float(closed_value),
                "delisting_write_down": float(adjustment),
                "proxy_events": len(actions),
            }
        )
        if mark.nav != mark.cash + mark.market_value:
            raise ValueError("Closing NAV reconciliation failed")
        for sid, qty in sorted(r.positions.items()):
            closed = sid in closed_holds
            price = ZERO if closed and valuation == "zero" else r.prices[sid]
            positions.append(
                {
                    "trade_date": d,
                    "security_id": sid,
                    "shares": qty,
                    "mark": float(price),
                    "last_market_mark": float(r.prices[sid]),
                    "delisted": closed,
                    "market_value": float(qty * price),
                    "weight": float(qty * price / mark.nav),
                }
            )
        previous, prev_mark, official_basis, prev_session = (
            today,
            mark.nav,
            next_basis,
            d,
        )

    result = nav_metrics(
        marks,
        sessions[0],
        r.initial_cash,
        periods=settings.annualization,
        risk_free=settings.annual_risk_free_rate,
    )
    frame = pd.DataFrame(daily)
    result.update(
        {
            "strategy": strategy,
            "start": str(sessions[0]),
            "end": str(sessions[-1]),
            "initial_cash_cny": float(r.initial_cash),
            "sleeves": sleeve_count,
            "end_nav": float(marks[-1].nav),
            "mean_cash_weight": (frame.cash / frame.nav).mean(),
            "mean_holdings": frame.n_holdings.mean(),
            "annual_gross_turnover": frame.turnover.mean() * settings.annualization,
            "share_fill_fraction": frame.filled_shares.sum()
            / max(1, frame.requested_shares.sum()),
            "full_order_fraction": frame.orders_fully_filled.sum()
            / max(1, frame.n_orders.sum()),
            "mean_target_weight_realized": (
                float(frame.target_weight_realized.mean())
                if frame.n_targets.any()
                else None
            ),
            "overflow_share_fraction": frame.overflow_shares.sum()
            / max(1, frame.filled_shares.sum()),
            "fees_paid": frame.fees.sum(),
            "modeled_slippage_paid": frame.modeled_slippage.sum(),
            "proxy_adjustments": len(actions_log),
            "max_stale_weight": (frame.stale_value / frame.nav).max(),
            "terminal_stale_positions": int(frame.stale_positions.iloc[-1]),
            "terminal_delisted_positions": int(frame.delisted_positions.iloc[-1]),
            "terminal_delisted_value": float(frame.delisted_value.iloc[-1]),
            "terminal_delisting_write_down": float(frame.delisting_write_down.iloc[-1]),
            "st_exit_fills": sum(
                row["session_is_st"] and row["side"] == "sell" for row in trades
            ),
            "below_buy_lot": stats["below_buy_lot"],
            "orders": int(frame.n_orders.sum()),
            "fills": int(frame.n_fills.sum()),
            "unfilled_reasons": dict(reasons),
            "exceptions": dict(stats),
        }
    )
    for f, v in (
        ("nav", frame),
        ("positions", pd.DataFrame(positions)),
        ("fills", pd.DataFrame(trades)),
        ("orders", pd.DataFrame(orders_log)),
        ("order_events", pd.DataFrame(lifecycle_rows)),
        ("proxy_actions", pd.DataFrame(actions_log)),
    ):
        write_frame(destination / f"{f}.parquet", v)
    if sleeve_rows:
        write_frame(destination / "sleeves.parquet", pd.DataFrame(sleeve_rows))
    values = [
        format(result[key], spec) if result[key] is not None else "NA"
        for key, spec in (("sharpe", ".3f"), ("calmar", ".3f"), ("cagr", ".2%"))
    ]
    print(
        strategy,
        f"Sharpe {values[0]}, Calmar {values[1]}, CAGR {values[2]}",
        flush=True,
    )
    return strategy, result


def plot_curves(curves: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, height_ratios=(2, 1), layout="constrained"
    )
    colors = {
        "direction_equal": "#156a66",
        "ic_weight": "#407cb4",
        "ols": "#8b7551",
        "ridge": "#7965a6",
        "rf": "#cf6139",
        "xgboost": "#34465d",
    }
    aliases = {
        "direction_equal": "direction equal",
        "ic_weight": "IC weighted",
        "ols": "OLS",
        "ridge": "Ridge",
        "rf": "RF",
        "xgboost": "XGBoost",
    }
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    if len(summary) > 12:
        curves = curves[curves.strategy.isin(summary.nlargest(8, "sharpe").strategy)]
    for i, (name, sub) in enumerate(curves.groupby("strategy", sort=True)):
        transform, method = name.split("_", 1)
        values = sub.nav / sub.nav.iloc[0]
        rankx = transform == "rankx"
        color, linestyle = colors.get(method, palette[i % len(palette)]), (
            "-" if rankx else "--"
        )
        transform_label = {"rankx": "RankX", "zscore": "z-score", "raw": "Raw X"}.get(
            transform, transform
        )
        label = f"{transform_label} {aliases.get(method, method.replace('_', ' '))}"
        top.plot(
            sub.trade_date,
            values,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=1.65 if method == "direction_equal" else 1.15,
            alpha=0.9,
        )
        if name in {
            "rankx_direction_equal",
            str(summary.sort_values("sharpe", ascending=False).iloc[0].strategy),
            "rankx_rf",
        }:
            bottom.plot(
                sub.trade_date,
                (values / values.cummax() - 1) * 100,
                color=color,
                linestyle=linestyle,
                label=label,
            )
    top.axhline(1, linewidth=0.7, color="#9ca3af")
    fig.suptitle(
        f"A-share signals | {curves.trade_date.min():%Y-%m-%d} to {curves.trade_date.max():%Y-%m-%d}"
    )
    top.set(ylabel="NAV (initial = 1)")
    bottom.set(ylabel="Drawdown (%)", xlabel="Research test period")
    top.legend(
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0, 1.015, 1, 0.1),
        mode="expand",
        frameon=False,
        fontsize=8,
        borderaxespad=0,
    )
    bottom.legend(loc="lower left", frameon=False)
    start, end = curves.trade_date.min(), curves.trade_date.max()
    year_starts = [start, *pd.date_range(start, end, freq="YS")]
    bottom.set_xticks(year_starts, [str(d.year) for d in year_starts])
    bottom.set_xlim(start, end)
    for ax in (top, bottom):
        ax.grid(alpha=0.23, linewidth=0.6)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(
    source: Path,
    output: Path,
    workers: int,
    events: Path | None = None,
    strategy: str | None = None,
    delisted_valuation: str | None = None,
    slippage: str | None = None,
    st_exit_discount_bps: float | None = None,
    portfolio_config: Path | None = None,
    external_exposure: Path | None = None,
    replay_config: Path | None = None,
    planning_market: Path | None = None,
    portfolio_inputs: Path | None = None,
    allocation_bundle: Path | None = None,
    evaluation_authorization: Path | None = None,
    execution_config: Path | None = None,
) -> None:
    manifest_path = source / "manifest.json"
    receipt = load_json(manifest_path)
    valuation = delisted_valuation or (
        "zero" if "listing_notices_sha256" in receipt else "carry_last"
    )
    effective_config = replay_config or CONFIG
    config = yaml.safe_load(effective_config.read_text(encoding="utf-8"))
    if slippage:
        config["execution"]["slippage"] = slippage
    minimum_age = receipt.get("minimum_listing_age_days", 0)
    discount = (
        (50.0 if minimum_age else 0.0)
        if st_exit_discount_bps is None
        else st_exit_discount_bps
    )
    if not isfinite(discount) or not 0 <= discount < 10_000:
        raise ValueError("Invalid ST exit discount")
    if discount and not minimum_age:
        raise ValueError(
            "ST exit discounts require the staged stock pool with listing-age rules"
        )
    config["execution"]["st_exit_discount_bps"] = discount
    overflow_mode = config["execution"]["slippage"] == "vwap_with_impact"
    first, last = config["first_mark"], config["last_mark"]
    evaluation_scope = None
    boundary = pd.Timestamp("2025-01-01")
    if evaluation_authorization is not None:
        from quant_research.holdout_authorization import (
            evaluation_scope as authorized_scope,
        )

        evaluation_scope = authorized_scope(evaluation_authorization, first, last)
        boundary = evaluation_scope["end"]
        if (
            not receipt["holdout_accessed"]
            or receipt.get("evaluation_authorization_sha256")
            != evaluation_scope["config_sha256"]
        ):
            raise ValueError("Staging lacks matching evaluation authorization")
        if allocation_bundle is not None or execution_config is None:
            raise ValueError(
                "Fixed evaluation requires its dated fee contract and original allocator"
            )
    if (
        (receipt["holdout_accessed"] and evaluation_scope is None)
        or receipt["first_session"] != str(first)
        or receipt["last_session"] != str(last)
        or pd.Timestamp(last) >= boundary
    ):
        raise ValueError(
            "Replay requires matching research-only staging dates ending before 2025"
        )
    for f, expected in receipt["files"].items():
        if sha256_file(source / f) != expected:
            raise ValueError(f"Staging content changed: {f}")
    with exclusive_lock(output / ".replay.lock"):
        if (output / "manifest.json").exists():
            raise FileExistsError(output / "manifest.json")
        m = pd.read_parquet(source / "market.parquet")
        declared = set(receipt.get("strategies", []))
        portfolios = (
            read_portfolios(portfolio_config, declared, receipt["candidate_depth"])
            if portfolio_config and declared
            else {}
        )
        chosen_sources = {
            source
            for name, p in portfolios.items()
            if strategy is None or name == strategy
            for source in (p.source, p.weight_score_source)
            if source is not None
        }
        ranks = pd.read_parquet(
            source / "targets.parquet",
            filters=(
                [("strategy", "in", sorted(chosen_sources))] if chosen_sources else None
            ),
        )
        m["trade_date"] = m["trade_date"].dt.date
        m["first_trade_date"] = m["first_trade_date"].dt.date
        ranks["trade_date"] = ranks["trade_date"].dt.date
        ranks["signal_date"] = ranks["signal_date"].dt.date
        for f in (m, ranks):
            if not f["trade_date"].between(first, last).all():
                raise ValueError("Dates outside the study period")
        markets = {
            d: dict(
                zip(group["security_id"], group.itertuples(index=False), strict=True)
            )
            for d, group in m.groupby("trade_date", sort=False)
        }
        targets = {
            str(name): {
                d: (part["signal_date"].iloc[0], tuple(part["security_id"]))
                for d, part in rows.groupby("trade_date", sort=False)
            }
            for name, rows in ranks.groupby("strategy", sort=False)
        }
        sessions = [date.fromisoformat(d) for d in receipt["sessions"]]
        expected = chosen_sources or declared or set(targets)
        if (
            set(markets) != set(sessions)
            or not expected
            or set(targets) != expected
            or ("strategies" not in receipt and len(targets) != 12)
            or any(
                set(v)
                != set(
                    sessions[1:]
                    if receipt.get("complete_decisions")
                    else sessions[1:-2]
                )
                for v in targets.values()
            )
        ):
            raise ValueError(
                "Expected the planned universe, complete dates and declared candidates"
            )
        if portfolio_config and not portfolios:
            portfolios = read_portfolios(
                portfolio_config, expected, receipt["candidate_depth"]
            )
        choices = [strategy] if strategy else list(portfolios or targets)
        execution_window = receipt.get("execution_window", ["14:50", "14:55"])
        if execution_window not in (["14:50", "14:55"], ["09:40", "09:45"]):
            raise ValueError("Unsupported staged execution window")
        morning = execution_window == ["09:40", "09:45"]
        if any(
            (portfolios[name].morning_window if name in portfolios else False)
            != morning
            for name in choices
        ):
            raise ValueError("Portfolio clock and staged minute window differ")
        if any(name not in (portfolios or targets) for name in choices):
            raise ValueError("Replay candidate is not configured")
        optimizers = {
            name: (portfolios[name].weight_score_source or portfolios[name].source)
            for name in choices
            if name in portfolios and portfolios[name].output_transform is not None
        }
        by_source = {}
        if optimizers:
            if not receipt.get("normalized_scores"):
                raise ValueError(
                    "Stage the full-cross-section score transforms for optimization"
                )
            selected = ranks.loc[ranks.strategy.isin(set(optimizers.values()))]
            columns = ["score", "score_zscore", "score_rank"]
            by_source = {
                source: {
                    day: CandidateScores(
                        pd.Index(group.security_id), group[columns].to_numpy()
                    )
                    for day, group in rows.groupby("trade_date", sort=False)
                }
                for source, rows in selected.groupby("strategy", sort=False)
            }
            del selected
        optimization_scores = {
            name: by_source[source] for name, source in optimizers.items()
        }
        need_capacity = any(
            portfolios[name].capacity_penalty_bps
            for name in choices
            if name in portfolios
        )
        if need_capacity and not overflow_mode:
            raise ValueError(
                "Capacity penalties require the tiered participation model"
            )
        need_planning = any(
            portfolios[name].adaptive_min is not None
            or portfolios[name].tail_rank_bonus
            for name in choices
            if name in portfolios
        )
        planning_source = None
        if planning_market is not None:
            warm = pd.read_parquet(
                planning_market, filters=[("trade_date", "<=", pd.Timestamp(last))]
            )
            if warm.trade_date.max() >= boundary:
                raise ValueError("Planning history crossed the sealed boundary")
            planning_source = sha256_file(planning_market)
        else:
            warm = m
        liquidity_history = (
            window_liquidity(warm) if need_capacity or need_planning else None
        )
        del warm
        del m, ranks
        need_risk = any(
            portfolios[name].weighting != "score_tilt" for name in optimization_scores
        ) or any(
            portfolios[name].volatility_weight_power
            for name in choices
            if name in portfolios
        )
        risk_history = (
            read_return_history(DAILY, load_json(DAILY / "manifest.json"), last)
            if need_risk
            else None
        )
        sector_data = (
            sectors_at_signal(DAILY, load_json(DAILY / "manifest.json"), first, last)
            if any(
                portfolios[name].sector_limit is not None
                for name in choices
                if name in portfolios
            )
            else {}
        )
        exposure_path = ROOT / "data/a_share_full/benchmark_indices.parquet"
        exposures = (
            market_exposure(exposure_path, last)
            if any(
                portfolios[name].exposure_mode for name in choices if name in portfolios
            )
            else {}
        )
        external_provenance = None
        if external_exposure is not None:
            if evaluation_scope is None:
                extra_exposures, external_provenance = external_exposures(
                    external_exposure, last
                )
            else:
                from quant_research.holdout_authorization import frozen_exposures

                extra_exposures, external_provenance = frozen_exposures(
                    external_exposure, last, evaluation_scope
                )
            exposures.update(extra_exposures)
        if any(
            portfolios[name].exposure_mode
            and portfolios[name].exposure_mode not in exposures
            for name in choices
            if name in portfolios
        ):
            raise ValueError("Portfolio exposure mode has no verified source")
        thresholds = {
            limit
            for name in choices
            if name in portfolios
            for limit in (
                portfolios[name].minimum_amount_20d,
                portfolios[name].retain_amount_20d,
            )
            if limit
        }
        liquidity = read_liquidity(sessions, thresholds) if thresholds else {}
        stock_gates, stock_gate_source = {}, None
        if any(portfolios[name].entry_gate for name in choices if name in portfolios):
            stock_gate_source = load_json(DAILY / "manifest.json")[
                "preprocessing_source_panel"
            ]
            gate_root = Path(stock_gate_source["path"])
            if (
                sha256_file(gate_root / "manifest.json")
                != stock_gate_source["manifest_sha256"]
            ):
                raise ValueError("Changed original stock-gate source")
            stock_gates = read_stock_gates(
                gate_root, load_json(gate_root / "manifest.json"), first, last
            )
        portfolio_risk, market_return_views, portfolio_provenance = None, {}, None
        if portfolio_inputs is not None:
            from quant_research.portfolio_risk_inputs import read_risk_inputs

            portfolio_provenance = load_json(portfolio_inputs / "manifest.json")
            if (
                portfolio_provenance["holdout_accessed"] and evaluation_scope is None
            ) or portfolio_provenance["last_label_known"] >= portfolio_provenance[
                "training_cutoff_exclusive"
            ]:
                raise ValueError("Portfolio forecasts have immature training labels")
            risk_path = ROOT / portfolio_provenance["risk_cache"]["path"]
            view_path = portfolio_inputs / portfolio_provenance["market_views"]["path"]
            if (
                sha256_file(risk_path) != portfolio_provenance["risk_cache"]["sha256"]
                or sha256_file(view_path)
                != portfolio_provenance["market_views"]["sha256"]
            ):
                raise ValueError("Changed portfolio risk or market forecasts")
            portfolio_risk = read_risk_inputs(risk_path)
            if portfolio_risk.dates.max() >= np.datetime64(boundary):
                raise ValueError("Portfolio inputs crossed the sealed boundary")
            views = pd.read_parquet(view_path)
            views.trade_date = pd.to_datetime(views.trade_date)
            if (
                views.trade_date.duplicated().any()
                or views.trade_date.max() >= boundary
                or not np.isfinite(views.market_mean5d).all()
            ):
                raise ValueError("Invalid causal market-return views")
            from quant_research.research_review import validate_training_segments

            if evaluation_scope is None:
                validate_training_segments(views.trade_date, portfolio_provenance)
            else:
                from quant_research.holdout_authorization import (
                    validate_frozen_forecast,
                )

                validate_frozen_forecast(
                    views.trade_date, portfolio_provenance, evaluation_scope
                )
            market_return_views = dict(
                zip(views.trade_date.dt.date, views.market_mean5d, strict=True)
            )
        if (
            any(
                portfolios[name].volatility_impact_coefficient
                or portfolios[name].weighting in {"stock_cash_qp", "joint_cash_qp"}
                for name in choices
                if name in portfolios
            )
            and portfolio_risk is None
        ):
            raise ValueError("Stock-aware impact and QP require causal risk inputs")
        notices = read_listing_notices(events, last)
        listing_digest = sha256_file(events) if events else None
        if (
            "listing_notices_sha256" in receipt
            and listing_digest != receipt["listing_notices_sha256"]
            or valuation == "zero"
            and events is None
        ):
            raise ValueError(
                "Delisted valuation and screened scores require their listing notices"
            )
        restrictions = {d: restrictions_at(notices, d) for d in sessions}
        halted, ordinals = {}, None
        if minimum_age:
            coverage = ROOT / "data/a_share_full/instrument_coverage.parquet"
            if sha256_file(coverage) != receipt["listing_age_source_sha256"]:
                raise ValueError(
                    "Listing-age source differs from the score preparation"
                )
            calendar = pd.read_parquet(
                ROOT / "data/a_share_full/calendar.parquet",
                columns=["cal_date"],
                filters=[
                    ("is_open", "=", "1"),
                    ("cal_date", ">=", "2019-12-01"),
                    ("cal_date", "<=", str(last)),
                ],
            )
            days = sorted(pd.to_datetime(calendar.cal_date).dt.date.unique())
            if [d for d in days if d >= first] != sessions:
                raise ValueError("Execution and listing-session calendars differ")
            ordinals = {day: i for i, day in enumerate(days)}
        if overflow_mode or minimum_age:
            if sha256_file(DAILY / "manifest.json") != receipt["daily_manifest_sha256"]:
                raise ValueError("Staged market and daily status source must agree")
            states, halted = security_status_history(sessions, restrictions)
            write_frame(output / "security_status.parquet", states)
            del states
        allocation_engines, allocation_provenance = {}, None
        if allocation_bundle is not None:
            from quant_research.advanced_portfolio import load_allocator_bundle

            allocation_engines, allocation_provenance = load_allocator_bundle(
                allocation_bundle, choices
            )
        CONTEXT.update(
            config=config,
            market=markets,
            sessions=sessions,
            targets=targets,
            output=output,
            restrictions=restrictions,
            delisted_valuation=valuation,
            halted=halted,
            minimum_listing_age_days=minimum_age,
            session_ordinals=ordinals,
            portfolios=portfolios,
            liquidity=liquidity,
            optimization_scores=optimization_scores,
            return_history=risk_history,
            portfolio_risk=portfolio_risk,
            market_return_views=market_return_views,
            allocation_engines=allocation_engines,
            execution_config=execution_config,
            liquidity_history=liquidity_history,
            sectors=sector_data,
            exposures=exposures,
            stock_gates=stock_gates,
        )
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            completed = dict(pool.map(run_one, choices))
        summary = pd.DataFrame(
            [
                {k: v for k, v in res.items() if not isinstance(v, dict)}
                for res in completed.values()
            ]
        ).sort_values("sharpe", ascending=False)
        curves = pd.concat(
            [pd.read_parquet(output / s / "nav.parquet") for s in completed],
            ignore_index=True,
        )
        curves["trade_date"] = pd.to_datetime(curves["trade_date"])
        summary.to_csv(output / "summary.csv", index=False)
        write_frame(output / "nav_curves.parquet", curves)
        plot_curves(curves, summary, output / "nav_curves.png")
        files = [
            p
            for p in output.rglob("*")
            if p.is_file() and p.suffix in {".csv", ".png", ".parquet"}
        ]
        manifest = {
            "protocol": config["protocol"],
            "holdout_accessed": evaluation_scope is not None,
            "sessions": len(sessions),
            "first_mark": str(first),
            "last_mark": str(last),
            "strategy_count": len(completed),
            "replay_config_sha256": sha256_file(effective_config),
            "planning_market_sha256": planning_source,
            "execution_config_sha256": sha256_file(EXECUTION_CONFIG),
            "market_sha256": sha256_file(manifest_path),
            "runner_sha256": sha256_file(Path(__file__)),
            "evaluation_authorization_sha256": (
                evaluation_scope["config_sha256"] if evaluation_scope else None
            ),
            "evaluation_fee_config_sha256": (
                sha256_file(execution_config) if execution_config else None
            ),
            "listing_notices_sha256": listing_digest,
            "delisted_valuation": valuation,
            "execution": config["execution"],
            "portfolio_config_sha256": (
                sha256_file(portfolio_config) if portfolio_config else None
            ),
            "portfolios": {
                name: asdict(policy)
                for name, policy in portfolios.items()
                if name in completed
            },
            "minimum_listing_age_days": minimum_age,
            "daily_status_manifest_sha256": (
                receipt["daily_manifest_sha256"]
                if overflow_mode or minimum_age
                else None
            ),
            "external_exposure_source": external_provenance,
            "stock_gate_source": stock_gate_source,
            "portfolio_inputs": portfolio_provenance,
            "allocation_adapter": allocation_provenance,
            "exposure_source_sha256": sha256_file(exposure_path) if exposures else None,
            "plot_version": version("matplotlib"),
            "results": completed,
            "files": {str(p.relative_to(output)): sha256_file(p) for p in files},
        }
        scratch = output / "manifest.partial"
        scratch.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        scratch.replace(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=MARKET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--listing-notices", type=Path)
    parser.add_argument("--strategy")
    parser.add_argument("--delisted-valuation", choices=DELISTED_VALUATIONS)
    parser.add_argument(
        "--slippage", choices=("adverse", "vwap_only", "vwap_with_impact")
    )
    parser.add_argument("--st-exit-discount-bps", type=float)
    parser.add_argument("--portfolio-config", type=Path)
    parser.add_argument("--external-exposure", type=Path)
    options = parser.parse_args()
    run(
        options.source,
        options.output,
        options.workers,
        options.listing_notices,
        options.strategy,
        options.delisted_valuation,
        options.slippage,
        options.st_exit_discount_bps,
        options.portfolio_config,
        options.external_exposure,
    )
