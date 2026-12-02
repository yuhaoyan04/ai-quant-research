"""Preserve valid incumbents; liquidity screens apply to new investment only."""

import numpy as np
from collections import Counter


def select_members(
    eligible,
    sleeve,
    policy,
    book,
    refresh,
    budget,
    account,
    today,
    signal,
    liquidity,
    reference,
    *,
    nav,
    risk_inputs
):
    from quant_research.close1d_allocation import retain_ranked

    if not eligible or budget <= 0:
        return policy.top_k, [], 0.0
    estimate = risk_inputs.at(signal, eligible)
    if estimate["source_date"] > np.datetime64(signal):
        raise ValueError("Future membership liquidity estimate")
    observed = liquidity.amounts(signal, eligible)
    # Identical fallback to invested_allocation.allocation, including cold start.
    window = np.where(observed > 0, observed, 0.01 * estimate["adv"])
    capacity = 0.05 * np.maximum(window, 0)
    passive = Counter()
    for i, other in enumerate(book.sleeves):
        if i != refresh:
            passive.update(other.positions)
    shared = frozenset(passive)
    resources = {}
    incumbents = set(sid for sid in eligible if sleeve.positions.get(sid, 0) > 0)
    for sid, amount in zip(eligible, capacity):
        quote = reference(today.get(sid))
        price = quote[0] if quote else account.prices.get(sid, 0)
        own = float(sleeve.positions.get(sid, 0) * price)
        room = max(0, 0.02 * float(nav) - float(passive.get(sid, 0) * price))
        resources[sid] = min(own + (float(amount) if quote else 0.0), room)
    goal = float(budget) * policy.stock_budget
    sizes = list(
        range(policy.adaptive_min or policy.top_k, policy.top_k, policy.adaptive_step)
    ) + [policy.top_k]
    sizes = [n for n in sizes if n >= len(incumbents)] or [policy.top_k]
    for size in sizes:
        pool = [
            sid
            for sid in eligible
            if sid in incumbents or resources[sid] >= goal / size - 1e-6
        ]
        chosen = retain_ranked(
            pool,
            sleeve.positions,
            size,
            shared_holdings=shared,
            rank_bonus=policy.overlap_rank_bonus,
        )
        # QP can allocate unequally up to 2/N. Do not require each incumbent to
        # meet a fresh equal-weight purchase threshold.
        coverage = (
            sum(
                min(2 * float(budget) / max(1, len(chosen)), resources[sid])
                for sid in chosen
            )
            / goal
        )
        if len(chosen) == size and coverage >= 1 - 1e-8:
            return size, chosen, coverage
    # Honor the existing exit buffer. Fill vacancies using feasible resources;
    # an incumbent's falling volume alone must never force liquidation.
    rank = {sid: i for i, sid in enumerate(eligible)}
    keep = set(sid for sid in eligible if sid in incumbents)
    room = max(0, policy.top_k - len(keep))
    add = sorted(
        (sid for sid in eligible if sid not in keep),
        key=lambda sid: (-resources[sid], rank[sid]),
    )[:room]
    selected = keep | set(add)
    chosen = [sid for sid in eligible if sid in selected]
    coverage = (
        sum(
            min(2 * float(budget) / max(1, len(chosen)), resources[sid])
            for sid in chosen
        )
        / goal
    )
    return policy.top_k, chosen, coverage
