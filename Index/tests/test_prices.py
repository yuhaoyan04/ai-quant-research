import numpy as np
import pandas as pd
from index_research.prices import adjust_year
from index_research.reference import reference_gross
from index_research.replication import drift_weights


def test_verified_cash_dividend_retains_market_gap():
    f = pd.DataFrame(
        dict(
            security_id=["sh.600039"] * 2,
            trade_date=pd.to_datetime(["2019-07-17", "2019-07-18"]),
            mark_close=[3.58, 3.49],
            pre_close=[3.58, 3.53],
            open=[3.58, 3.52],
            high=[3.58, 3.52],
            low=[3.58, 3.48],
            close=[3.58, 3.49],
            observed_trade=True,
            execution_eligible=True,
        )
    )
    columns = [
        "mark_close",
        "session",
        "adjustment_segment",
        "adjustment_scale",
        "adjusted_mark_close",
    ]
    out, _, _ = adjust_year(f, pd.DataFrame(columns=columns), 0)
    assert np.isclose(out.reference_proxy_return.iloc[1], 3.49 / 3.53 - 1)
    assert np.isclose(
        out.adjusted_open.iloc[1] / out.adjusted_close.iloc[0] - 1, 3.52 / 3.53 - 1
    )


def test_unverified_gap_never_turns_into_an_inferred_dividend():
    f = pd.DataFrame(
        dict(observed_trade=[True], mark_close=[9.0], pre_close=[10.0], close=[9.0])
    )
    r = reference_gross(f, pd.Series([10.0]), pd.Series([True]))
    assert r.isna().all()


def test_index_weights_drift_instead_of_daily_reset():
    r, w = drift_weights([0.5, 0.5], [0.02, 0])
    assert np.isclose(r, 0.01) and np.allclose(w, [0.51 / 1.01, 0.5 / 1.01])
