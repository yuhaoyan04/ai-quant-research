import numpy as np
import pandas as pd
import pytest
from quant_research.rich_factor_library import calculate, ema, pending_catalog


def sample(n=600):
    rng = np.random.default_rng(1)
    market = rng.normal(0, 0.012, n)
    r = 0.5 * market + rng.normal(0, 0.014, n)
    c = 20 * np.exp(np.cumsum(r))
    o = c * np.exp(rng.normal(0, 0.006, n))
    return pd.DataFrame(
        dict(
            open=o,
            high=np.maximum(o, c) * 1.01,
            low=np.minimum(o, c) * 0.99,
            close=c,
            pre_close=np.r_[c[0], c[:-1]],
            volume=rng.integers(100000, 1000000, n),
            amount=rng.lognormal(18, 1, n),
            turnover_ratio=rng.uniform(0.01, 0.1, n),
            qfq_log_scale=np.zeros(n),
            session_id=np.arange(n),
            market_return=market,
            market_log_index=np.cumsum(np.log1p(market)),
            pe_ttm=rng.uniform(8, 30, n),
            pb_mrq=rng.uniform(1, 4, n),
            ps_ttm=rng.uniform(1, 5, n),
            pcf_ncf_ttm=rng.uniform(10, 50, n),
        )
    )


def test_all_formulas_with_independent_window_backend():
    f = sample()
    a = calculate(f)
    b = calculate(f, reference=True)
    assert len(a.columns) > 140 and a.columns.is_unique
    assert a.columns.tolist() == [m["name"] for m in a.attrs["catalog"]]
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7, equal_nan=True)
    assert not np.isinf(a.to_numpy()).any()


def test_future_truncation_and_anchor_invariance():
    f = sample()
    expected = calculate(f)
    np.testing.assert_allclose(
        calculate(f.iloc[:420]),
        expected.iloc[:420],
        rtol=1e-9,
        atol=1e-8,
        equal_nan=True,
    )
    f.qfq_log_scale += 4
    np.testing.assert_allclose(
        calculate(f), expected, rtol=1e-9, atol=1e-8, equal_nan=True
    )


def test_split_invariance_except_explicit_float_share_proxy():
    f = sample()
    a = calculate(f)
    f.loc[300:, ["open", "high", "low", "close", "pre_close"]] /= 2
    f.loc[300:, "volume"] *= 2
    f.loc[300:, "qfq_log_scale"] += np.log(2)
    b = calculate(f)
    cols = [c for c in a if not c.startswith("float_share_change_proxy_")]
    np.testing.assert_allclose(a[cols], b[cols], rtol=1e-5, atol=1e-7, equal_nan=True)


def test_independent_examples_and_strict_warmup():
    f = sample()
    a = calculate(f)
    c = f.close.to_numpy()
    r = c[1:] / c[:-1] - 1
    assert a.log_momentum_10d.iloc[100] == pytest.approx(np.log(c[100] / c[90]))
    assert a.return_es05_20d.iloc[:20].isna().all()
    assert a.return_es05_20d.iloc[100] == pytest.approx(min(r[80:100]))
    tp = (f.high + f.low + f.close) / 3
    z = tp.iloc[73:101].to_numpy()
    assert a.cci_28d.iloc[100] == pytest.approx(
        (z[-1] - z.mean()) / (0.015 * abs(z - z.mean()).mean())
    )
    assert a.roe_proxy_change_63d.iloc[100] == pytest.approx(
        f.pb_mrq.iloc[100] / f.pe_ttm.iloc[100] - f.pb_mrq.iloc[37] / f.pe_ttm.iloc[37]
    )


def test_missing_fundamentals_never_invented():
    f = sample()
    f[["pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm"]] = np.nan
    a = calculate(f)
    cols = [
        m["name"]
        for m in a.attrs["catalog"]
        if m["family"] in ("quality_proxy", "value")
    ]
    assert a[cols].isna().all().all()
    assert all(x["status"] == "awaiting_statement_source" for x in pending_catalog())
    assert not set(a) & {x["name"] for x in pending_catalog()}


def test_market_pairs_exclude_nonconsecutive_sessions():
    f = sample()
    f.loc[300:, "session_id"] += 5
    a = calculate(f)
    assert a.calendar_aligned_beta_20d.iloc[300:320].isna().all()
    assert a.observation_gap_fraction_20d.iloc[300] == pytest.approx(5 / 19)


def test_seeded_ema_and_missing_reset():
    x = np.array([1, 2, 3, 4, np.nan, 5, 6, 7, 8])
    a = ema(x, 3)
    assert np.isnan(a[0]) and a[2] == 2 and a[3] == 3
    assert np.isnan(a[4:7]).all() and a[7] == 6 and a[8] == 7
