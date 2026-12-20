"""Regression cases for as-of ranks, right censoring and missing labels."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from index_research import features as m


def fixture(calendar, mutate_after=None):
    frames = []
    for pos, key in enumerate(["sh.A", "sz.B", "bj.C"]):
        n = len(calendar)
        t = np.arange(n)
        mark = 10 * np.exp(0.0005 * (pos + 1) * t + 0.01 * np.sin(t / (pos + 1)))
        if mutate_after is not None and pos == 1:
            mark[t > mutate_after] *= 2
        ret = np.r_[np.nan, mark[1:] / mark[:-1] - 1]
        frames.append(
            pd.DataFrame(
                dict(
                    security_id=key,
                    trade_date=calendar,
                    available_date=calendar,
                    adjusted_mark_close=mark,
                    adjusted_open=mark * 0.998,
                    adjusted_high=mark * 1.01,
                    adjusted_low=mark * 0.99,
                    adjusted_close=mark,
                    amount=(1e6 + 100 * t) * (1 + pos),
                    reference_proxy_return=ret,
                    adjustment_segment=1,
                    adjustment_linked=t > 0,
                    is_st=0.0,
                    observed_trade=True,
                    execution_eligible=True,
                    price_treatment="observed",
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def evaluate(data, calendar, entries):
    ids = pd.Index(["bj.C", "sh.A", "sz.B"])
    raw = m.calculate(
        pa.Table.from_pandas(data, preserve_index=False),
        calendar,
        ids,
        entries,
        set(entries),
        set(entries),
    )
    return (
        m.rank_and_label(raw)[0].set_index(["trade_date", "security_id"]).sort_index()
    )


def test_end_anchor_rescaling_preserves_all_eighteen_raw_features_and_label():
    dates = pd.bdate_range("2022-01-01", periods=275)
    entries = dates[[260, 266]]
    original = fixture(dates)
    changed = original.copy()
    scale = changed.security_id.map({"sh.A": 0.3, "sz.B": 7.0, "bj.C": 1.7})
    for key in [
        "adjusted_mark_close",
        "adjusted_open",
        "adjusted_close",
        "adjusted_high",
        "adjusted_low",
    ]:
        changed[key] *= scale

    def calculate(data):
        return m.calculate(
            pa.Table.from_pandas(data, preserve_index=False),
            dates,
            pd.Index(["bj.C", "sh.A", "sz.B"]),
            entries,
            set(entries),
            set(entries),
        )

    before, after = calculate(original), calculate(changed)
    np.testing.assert_allclose(
        before[m.COLS], after[m.COLS], atol=1e-12, rtol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        before.open5d, after.open5d, atol=1e-12, rtol=1e-12, equal_nan=True
    )


def test_future_mutation_changes_labels_without_changing_current_X():
    dates = pd.bdate_range("2022-01-01", periods=275)
    entries = dates[[260, 266]]
    base = evaluate(fixture(dates), dates, entries)
    changed = evaluate(fixture(dates, 260), dates, entries)
    d = entries[0].date().isoformat()
    pd.testing.assert_frame_equal(
        base.loc[d, m.COLS], changed.loc[d, m.COLS], check_exact=True
    )
    assert base.loc[(d, "sz.B"), "open5d"] != changed.loc[(d, "sz.B"), "open5d"]
    source = fixture(dates)
    source.loc[
        source.security_id.eq("bj.C") & source.trade_date.eq(dates[265]),
        "observed_trade",
    ] = False
    missing = evaluate(source, dates, entries)
    assert missing.loc[(d, "bj.C"), "x_eligible"] and pd.isna(
        missing.loc[(d, "bj.C"), "open5d"]
    )
    pd.testing.assert_frame_equal(
        base.loc[d, m.COLS], missing.loc[d, m.COLS], check_exact=True
    )


def test_cross_year_maturity_right_censor_and_unavailable_history():
    dates = pd.bdate_range(end="2024-01-09", periods=275)
    entries = dates[[267, 273]]
    source = fixture(dates)
    source.loc[
        source.security_id.eq("sh.A") & source.trade_date.eq(dates[240]),
        "available_date",
    ] = dates[245]
    out = evaluate(source, dates, entries)
    early = out.loc[(dates[267].date().isoformat(), "sz.B")]
    assert (
        early.label_exit == dates[272].date().isoformat()
        and early.label_known == dates[273].date().isoformat()
    )
    assert dates[267].year < dates[273].year
    assert not early.label_known < dates[273].date().isoformat()
    assert (
        out.loc[(dates[267].date().isoformat(), "sh.A"), "x_reason"]
        == "insufficient_comparable_history"
    )
    late = out.loc[(dates[273].date().isoformat(), "sz.B")]
    assert (
        late.x_eligible
        and late.label_reason == "right_censored"
        and pd.isna(late.open5d)
        and pd.isna(late.label_known)
    )
