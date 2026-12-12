import numpy as np
import pandas as pd
from quant_research.research_prices_v81 import asof_prices


def test_future_action_cannot_change_prior_asof_price():
    history = pd.DataFrame(dict(security_id=["A"] * 4, trade_date=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
                                qfq_segment_start_session=[0] * 4, qfq_log_scale=[0, 0, np.log(2), np.log(2)],
                                observed_trade=[True] * 4, open=[10, 10, 5, 5], high=[10, 10, 5, 5], low=[10, 10, 5, 5], close=[10, 10, 5, 5]))
    early = asof_prices(history, "2024-01-03")
    np.testing.assert_array_equal(early.adjusted_close, [10, 10])
    late = asof_prices(history, "2024-01-05")
    np.testing.assert_allclose(late.adjusted_close, [5, 5, 5, 5])
    np.testing.assert_allclose(late.causal_close, [10, 10, 10, 10])
    np.testing.assert_array_equal(early.causal_close, late.causal_close.iloc[:2])


def test_segment_break_does_not_smooth_an_unproved_jump():
    history = pd.DataFrame(dict(security_id=["A", "A"], trade_date=pd.to_datetime(["2024-01-02", "2024-01-03"]),
                                qfq_segment_start_session=[0, 1], qfq_log_scale=[0, 0], observed_trade=[True] * 2,
                                open=[10, 2], high=[10, 2], low=[10, 2], close=[10, 2]))
    np.testing.assert_array_equal(asof_prices(history, "2024-01-03").adjusted_close, [10, 2])


def test_minute_asof_uses_the_same_cutoff_and_keeps_real_quantities(tmp_path):
    from types import SimpleNamespace
    from quant_research.research_prices_v81 import minute_prices_asof
    history = pd.DataFrame(dict(instrument_id=["A", "A"], security_id=["A", "A"],
                                trade_date=pd.to_datetime(["2024-01-02", "2024-01-03"]),
                                qfq_segment_start_session=[0, 0], qfq_log_scale=[0, np.log(2)],
                                observed_trade=[True, True], open=[10., 5.], high=[10., 5.], low=[10., 5.], close=[10., 5.]))
    history.to_parquet(tmp_path / "history.parquet", index=False)
    bars = pd.DataFrame(dict(security_id=["A"], trade_date=pd.to_datetime(["2024-01-02"]),
                             timestamp=pd.to_datetime(["2024-01-02 14:55"]), open=[10.], high=[10.],
                             low=[10.], close=[10.], shares=[80], amount=[800.],
                             quote_valid=[True], trades_valid=[True]))
    view = SimpleNamespace(root=tmp_path, day=lambda *args: bars)
    before = minute_prices_asof(view, "A", "2024-01-02", "2024-01-02")
    after = minute_prices_asof(view, "A", "2024-01-02", "2024-01-03")
    np.testing.assert_allclose(before.qfq_close, [10.])
    np.testing.assert_allclose(after.qfq_close, [5.])
    assert after.shares.iloc[0] == 80 and after.amount.iloc[0] == 800.
