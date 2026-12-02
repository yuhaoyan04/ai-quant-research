"""New liquidity entry rules cannot manufacture incumbent turnover."""

from types import SimpleNamespace as S
from datetime import date
import numpy as np
import pytest
from quant_research.stable_invested_members import select_members


def scenario(names, positions, amounts, adv, top=4, source=None):
    day = date(2020, 1, 2)
    p = S(
        top_k=top,
        adaptive_min=top,
        adaptive_step=1,
        stock_budget=0.99,
        overlap_rank_bonus=0,
    )
    sleeve = S(positions=positions, last_target_size=top)
    book = S(sleeves=[sleeve])
    today = {name: S(price=1.0, execution_volume=1.0) for name in names}
    liquidity = S(amounts=lambda signal, ids: np.array([amounts[n] for n in ids]))
    risk = S(
        at=lambda signal, ids: dict(
            source_date=np.datetime64(source or day),
            adv=np.array([adv[n] for n in ids]),
        )
    )
    return (
        names,
        sleeve,
        p,
        book,
        0,
        100.0,
        S(prices={}),
        today,
        day,
        liquidity,
        lambda row: (row.price, None),
    ), dict(nav=10000.0, risk_inputs=risk)


def test_valid_small_incumbent_is_not_retested_as_a_new_equal_weight_buy():
    names = ["a", "b", "c", "d", "e"]
    args, kw = scenario(
        names,
        {"a": 10},
        {n: 0.0 if n == "a" else 2000.0 for n in names},
        {n: 0.0 for n in names},
    )
    count, members, coverage = select_members(*args, **kw)
    assert count == 4 and members == ["a", "b", "c", "d"] and coverage >= 1
    args[7]["a"].execution_volume = 1e15
    assert select_members(*args, **kw) == (count, members, coverage)


def test_cold_start_uses_same_daily_adv_fallback_as_the_allocation():
    names = ["a", "b", "c", "d"]
    args, kw = scenario(
        names,
        {},
        dict.fromkeys(names, 0.0),
        {"a": 200.0, "b": 200.0, "c": 200000.0, "d": 200000.0},
        top=2,
    )
    _, members, coverage = select_members(*args, **kw)
    assert members == ["c", "d"] and coverage >= 1


def test_future_liquidity_estimate_cannot_choose_members():
    names = ["a", "b", "c", "d"]
    args, kw = scenario(
        names,
        {},
        dict.fromkeys(names, 0.0),
        dict.fromkeys(names, 200000.0),
        source=date(2020, 1, 3),
    )
    with pytest.raises(ValueError, match="Future"):
        select_members(*args, **kw)
