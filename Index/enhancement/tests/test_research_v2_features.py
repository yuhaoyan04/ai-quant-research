import numpy as np
import pandas as pd

from build_research_v2_features import raw_features, rank_append, NEW_COLS


def inputs():
    t = np.arange(100.)[:, None]
    c = pd.DataFrame(10*np.exp(.003*t+.01*np.sin(t)), columns=['a'])
    o = c*(1+.001*np.cos(t)); h = np.maximum(o, c)*1.01; l = np.minimum(o, c)*.99
    a = pd.DataFrame(1e7*(1+.1*np.sin(t)), columns=['a'])
    r = c.pct_change()
    return c, o, h, l, c, a, r


def test_future_price_and_amount_perturbation_does_not_change_past():
    args = inputs(); old = raw_features(*args)
    changed = []
    for x in args:
        x = x.copy(); x.iloc[90:] *= 10; changed.append(x)
    new = raw_features(*changed)
    for key in old: pd.testing.assert_frame_equal(old[key].iloc[:90], new[key].iloc[:90], check_exact=True)


def test_price_unit_invariance_and_amount_units():
    args = inputs(); original = raw_features(*args)
    changed = raw_features(*[v*100 if i < 5 else v for i, v in enumerate(args)])
    for k in original:
        np.testing.assert_allclose(original[k], changed[k], atol=1e-7, rtol=1e-7, equal_nan=True)


def test_constant_cross_section_missing_and_future_y_do_not_change_x():
    base = pd.DataFrame(dict(trade_date=['2020-01-06']*3, security_id=['a','b','c'], x_eligible=[True,True,False], target=[.1,-.1,100.]))
    raw = base[['trade_date','security_id']].copy()
    for c in NEW_COLS: raw[c] = [5.,5.,np.nan]
    a, _ = rank_append(base, raw)
    assert a.loc[:1, NEW_COLS].eq(0).all(axis=None)
    assert a.loc[2, NEW_COLS].isna().all()
    base.target = [np.nan, 1e6, -100.]
    b, _ = rank_append(base, raw)
    pd.testing.assert_frame_equal(a[NEW_COLS], b[NEW_COLS], check_exact=True)


def test_signed_amount_distinguishes_activity_on_updays():
    args = list(inputs()); first = raw_features(*args)
    args[5] = args[5]*(1+args[6].gt(0)*3)
    second = raw_features(*args)
    assert not np.isclose(first['signed_amount_share_20'].iloc[-1,0], second['signed_amount_share_20'].iloc[-1,0])


def test_rolling_slope_matches_independent_ols():
    args = inputs(); out = raw_features(*args)
    for n in [5,20,60]:
        y = np.log(args[0].iloc[-n:,0].to_numpy())
        slope = np.linalg.lstsq(np.c_[np.ones(n), np.arange(n)], y, rcond=None)[0][1]
        expected = slope/np.std(y, ddof=1)
        assert np.isclose(out[f'standardized_log_slope_{n}'].iloc[-1,0], expected, rtol=1e-9)
