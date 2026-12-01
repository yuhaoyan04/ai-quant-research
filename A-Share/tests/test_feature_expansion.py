import numpy as np
import pandas as pd
import pytest
from quant_research.feature_expansion import (
    calculate_segment,
    reference_segment,
    cross_section,
    NAMES,
)


def sample(n=180):
    rng = np.random.default_rng(42)
    c = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    h = np.maximum(o, c) * 1.01
    l = np.minimum(o, c) * 0.99
    return pd.DataFrame(
        dict(
            open=o,
            high=h,
            low=l,
            close=c,
            pre_close=np.r_[c[0], c[:-1]],
            amount=rng.lognormal(18, 1, n),
            qfq_log_scale=np.zeros(n),
        )
    )


def test_every_formula_against_independent_windows():
    f = sample()
    a = calculate_segment(f)
    b = reference_segment(f)
    assert a.columns.tolist() == NAMES
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_no_future_or_anchor_dependence():
    f = sample()
    expected = calculate_segment(f)
    np.testing.assert_allclose(
        calculate_segment(f.iloc[:100]), expected.iloc[:100], equal_nan=True, atol=1e-9
    )
    f["qfq_log_scale"] += 5
    np.testing.assert_allclose(
        calculate_segment(f), expected, equal_nan=True, atol=1e-9
    )


def test_split_dividend_and_amount_units_invariant():
    f = sample()
    expected = calculate_segment(f)
    # A factor-of-two split from day 80, offset by a factor-of-two action scale.
    f.loc[80:, ["open", "high", "low", "close", "pre_close"]] /= 2
    f.loc[80:, "qfq_log_scale"] += np.log(2)
    f.amount *= 100
    np.testing.assert_allclose(
        calculate_segment(f), expected, equal_nan=True, atol=2e-8
    )


def test_warmup_and_flat_window():
    f = sample()
    f.loc[:, ["open", "high", "low", "close", "pre_close"]] = 10.0
    a = calculate_segment(f)
    assert a["skew_20d"].isna().all()
    assert a["path_efficiency_20d"].isna().all()
    assert a["return_autocorr_20d"].isna().all()
    assert a["body_share_20d"].iloc[:19].isna().all()
    assert (a["body_share_20d"].iloc[19:] == 0).all()


@pytest.mark.parametrize("method", ["rankx", "gaussian", "zscore", "madz"])
def test_contemporaneous_fill_and_constant(method):
    x = np.array([[1, np.nan, 5], [np.nan, np.nan, 5], [3, np.nan, 5]], float)
    y = cross_section(x, method)
    assert np.isfinite(y).all()
    assert np.all(y[:, 1:] == 0)
    assert y[0, 0] < y[1, 0] < y[2, 0]


def test_preserve_infinity_rank_order():
    x = np.array([[-np.inf], [0], [np.nan], [np.inf]])
    y = cross_section(x, "rankx").ravel()
    assert y[0] < y[1] == y[2] < y[3]
    with pytest.raises(ValueError):
        cross_section(x, "zscore")
