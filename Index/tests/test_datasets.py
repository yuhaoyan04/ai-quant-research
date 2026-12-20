import numpy as np
import pandas as pd
import pytest
from index_research.datasets import (
    qfq_partition,
    valuation_factors,
    normalize_supplier_bars,
    lifecycle_state,
    listed_history,
)


def sample():
    return pd.DataFrame(
        dict(
            security_id=["a"] * 3,
            adjustment_segment=[1] * 3,
            adjustment_scale=[1.0, 2.0, 2.0],
            open=[10.0, 5.1, 5.5],
            high=[11.0, 6.0, 6.0],
            low=[9.0, 5.0, 5.0],
            close=[10.0, 5.5, 6.0],
            mark_close=[10.0, 5.5, 6.0],
            trade_status=[1, 0, 1],
        )
    )


def test_qfq_anchor_changes_scale_not_historical_return():
    q = sample()
    a = pd.Series([2.0], index=pd.MultiIndex.from_tuples([("a", 1)]))
    x = qfq_partition(q, a)
    y = qfq_partition(q, a * 7)
    np.testing.assert_allclose(x.qfq_close.pct_change().dropna(), [0.1, 6 / 5.5 - 1])
    np.testing.assert_allclose(
        x.qfq_close.pct_change(), y.qfq_close.pct_change(), equal_nan=True
    )
    assert x.qfq_close.iloc[-1] == q.close.iloc[-1]
    assert x.trading_state.iloc[1] == "suspended"
    with pytest.raises(ValueError):
        qfq_partition(q, a * 0)


def test_annotations_do_not_gate_research_fill_returns():
    q = pd.DataFrame(
        dict(
            security_id=["a"],
            reference_proxy_return=[0.1],
            open=[5.0],
            close=[5.5],
            execution_eligible=[False],
            trade_status=[0],
        )
    )
    over, intra, missing = valuation_factors(q, ["a", "b"])
    np.testing.assert_allclose(over, [1, 1])
    np.testing.assert_allclose(intra, [1.1, 1])
    assert missing.tolist() == [False, True]


def test_unpaired_provider_quote_is_not_a_fake_factor_or_halt():
    q = (
        sample()
        .iloc[:2]
        .assign(trade_date=["2024-01-02", "2024-01-03"], volume=0.0, amount=0.0)
    )
    x = normalize_supplier_bars(q, q.iloc[:1], instrument_id="sh.600000", source="test")
    assert x.factor_status.tolist() == ["paired_provider_qfq", "unpaired"]
    assert x.trading_state.tolist() == ["unknown", "unknown"]
    assert np.isnan(x.qfq_factor.iloc[1])


def test_old_ticker_termination_does_not_liquidate_new_alias():
    ending = pd.Series({"sz.000043": "2019-12-16", "sz.001914": None})
    assert lifecycle_state(
        ["sz.000043", "sz.001914"], "2020-01-02", ending
    ).tolist() == [True, False]


def test_pre_ipo_otc_history_cannot_enter_exchange_listed_dataset():
    q = pd.DataFrame(
        {"trade_date": pd.to_datetime(["2020-01-02", "2021-11-15", "2026-12-18"])}
    )
    assert len(listed_history(q, "bj.920000")) == 2
    assert len(listed_history(q, "bj.920097", "2026-12-18")) == 1
