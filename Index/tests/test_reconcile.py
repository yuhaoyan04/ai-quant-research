import numpy as np
import pandas as pd
import pytest
from index_research.reconcile import reference_patch, security_end_dates


def test_halt_is_valuation_not_fabricated_bar_and_open_gap_is_not_dividend():
    cal = pd.bdate_range("2024-01-02", periods=3)
    q = pd.DataFrame(
        dict(
            trade_date=cal[[0, 2]],
            open=[10.0, 8.0],
            high=[11.0, 10.0],
            low=[9.0, 7.0],
            close=[10.0, 9.0],
            pre_close=[10.0, 10.0],
            volume=[100.0, 200.0],
            amount=[1000.0, 1700.0],
        )
    )
    x = reference_patch(q, cal, "a", "a", [cal[1]])
    assert np.isnan(x.open.iloc[1]) and x.mark_close.iloc[1] == 10
    assert x.trading_state.iloc[1] == "suspended" and x.reference_proxy_return.iloc[
        -1
    ] == pytest.approx(-0.1)
    assert x.adjustment_scale.eq(1).all()
    with pytest.raises(ValueError):
        reference_patch(q, cal, "a", "a")


def test_lifecycle_handles_reused_codes_and_ongoing_alias():
    m = pd.DataFrame(
        dict(
            security_id=["same", "same", "old_entity", "new_entity"],
            instrument_id=["old", "new", "reused", "reused"],
            currently_listed=[False, True, False, True],
            delisting_date=["2019-12-16", None, "2006-10-20", None],
        )
    )
    end = security_end_dates(m)
    assert (
        pd.isna(end["same"])
        and pd.isna(end["new_entity"])
        and end["old_entity"] == pd.Timestamp("2006-10-20")
    )
