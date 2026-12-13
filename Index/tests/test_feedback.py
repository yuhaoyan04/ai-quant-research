from pathlib import Path
import sys

import numpy as np
import pandas as pd

from index_research.feedback import Feedback, ReferenceBook, observe


def book(day, arm="head"):
    return ReferenceBook(
        day, arm, pd.Index(["one", "two"]), np.array([0.08, -0.04]), 0.000002, day
    )


def quotes(day, x):
    return pd.DataFrame(
        {"reference_proxy_return": [x, 0.01], "available_date": [day, day]},
        index=["one", "two"],
    )


def test_decision_day_reference_uses_strictly_earlier_complete_book():
    dates = pd.Index(pd.bdate_range("2024-12-20", periods=30).strftime("%Y-%m-%d"))
    old = book(dates[0])
    clock = Feedback(dates, [], [], [old], dates[-1])
    for i in range(1, 22):
        clock.close(dates[i], quotes(dates[i], 0.001 * i))
        if i == 5:
            clock.add(book(dates[i]))
    assert clock.daily[4]["source_decision_date"] == dates[0]
    assert clock.daily[5]["source_decision_date"] == dates[5]
    w = clock.windows[0]
    assert (
        w["label_start"] == dates[1]
        and w["label_end"] == dates[20]
        and w["label_available_date"] == dates[21]
    )
    expected = np.arange(1, 21) * 0.001 * 0.08 - 0.01 * 0.04
    np.testing.assert_allclose(
        w["realized_variance_proxy"], expected.var(ddof=1), atol=1e-18
    )
    assert w["proxy_available"]


def test_invalid_and_late_receipts_differ_from_absent_valuation_carry():
    b = book("2024-12-30")
    q = quotes("2025-01-07", 0.01)
    r = observe(b, q, "2025-01-02", "2025-01-03", "2025-02-01")
    assert r["label_known_date"] == "2025-01-07"
    r = observe(b, q.iloc[:1], "2025-01-02", "2025-01-03", "2025-02-01")
    assert (
        r["proxy_available"]
        and not r["strict_available"]
        and r["unknown_legs"] == 1
        and r["z_proxy"] == 0.08 * 0.01
    )
    q.loc["two", "reference_proxy_return"] = np.nan
    r = observe(b, q, "2025-01-02", "2025-01-03", "2025-02-01")
    assert (
        not r["proxy_available"]
        and r["invalid_existing_row_legs"] == 1
        and np.isnan(r["z_proxy"])
    )


def test_future_labels_cannot_change_already_mature_fast_or_slow_multiplier():
    days = pd.Index(pd.bdate_range("2023-08-01", periods=200).strftime("%Y-%m-%d"))
    labels = [
        dict(
            label_day=day,
            source_arm="head",
            proxy_available=True,
            label_known_date=days[i + 1],
            z_proxy=0.001 * (-1) ** i,
            raw_forecast_variance=1e-7,
            unknown_legs=0,
        )
        for i, day in enumerate(days[:-1])
    ]
    windows = [
        dict(
            source_arm="head",
            source_decision_date=days[i],
            label_start=days[i + 1],
            label_end=days[i + 20],
            label_available_date=days[i + 21],
            proxy_available=True,
            forecast_variance=1e-7,
            realized_variance_proxy=3e-7,
            unknown_leg_days=0,
            unknown_abs_weight_day_sum=0.0,
        )
        for i in range(0, 160, 4)
    ]
    t = days[120]
    r = days[119]
    clock = Feedback(days, labels, windows, [book(days[110])], days[-1])
    before = clock.scales(t, r)["head"]
    assert (
        before["fast_available"]
        and before["slow_n"] >= 13
        and before["effective_k"] >= before["slow_k"]
    )
    for x in clock.daily:
        if x["label_known_date"] >= t or x["label_day"] >= r:
            x["z_proxy"] = -99.0
    for x in clock.windows:
        if x["label_available_date"] >= t or x["label_end"] >= r:
            x["realized_variance_proxy"] = 99.0
    assert before == clock.scales(t, r)["head"]
