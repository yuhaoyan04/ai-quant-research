from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_rich_factor_library import cross_factors


def frame():
    return pd.DataFrame(
        dict(
            trade_date=[pd.Timestamp("2019-01-02")] * 5,
            research_eligible=[True] * 4 + [False],
            earnings_yield_ttm=[1, 2, np.nan, 4, 100],
            momentum_120d=[4, 3, 2, 1, 100],
            roe_proxy=[1, 2, 3, 4, 100],
            book_to_price_mrq=[4, 3, 2, 1, 100],
            momentum_60d=[2, 1, 4, 3, 100],
            log_float_mcap=[1, 2, 3, 4, 100],
            turnover_mean_20d=[1, 2, 3, 4, 100],
            amihud_20d=[4, 3, 2, 1, 100],
        )
    )


def test_raw_interactions_keep_missing_components_missing():
    f = frame()
    out = cross_factors(f)
    assert np.isnan(out["value_momentum_interaction"][2])
    assert out["value_momentum_interaction"][0] == -1
    assert all(np.isnan(x[4]) for x in out.values())


def test_outside_pool_values_do_not_change_contemporaneous_cross_section():
    f = frame()
    a = cross_factors(f)
    f.loc[4, [c for c in f if c not in ("trade_date", "research_eligible")]] = 1e15
    b = cross_factors(f)
    for name in a:
        np.testing.assert_allclose(a[name], b[name], equal_nan=True)


def test_nonlinear_size_is_orthogonal_to_intercept_and_linear_size():
    f = frame()
    r = cross_factors(f)["nonlinear_size_residual"][:4]
    assert abs(r.sum()) < 1e-12 and abs(r @ np.arange(1, 5)) < 1e-12
