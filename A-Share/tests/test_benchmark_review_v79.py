import numpy as np
import pandas as pd
import pytest

from benchmark_review_v79 import price_returns


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0, -1])
def test_gap_invalidates_return_on_gap_and_first_close_after_gap(bad):
    rows = pd.DataFrame({"trade_date": list("abcd"), "instrument_id": "index", "close": [10, bad, 20, 22]})
    valid, returns = price_returns(rows, list("abcd"), ["index"])
    assert valid["index"].tolist() == [True, False, True, True]
    assert returns["index"].iloc[:3].isna().all()
    assert returns["index"].iloc[3] == pytest.approx(.1)


def test_entire_missing_session_cannot_be_skipped():
    rows = pd.DataFrame({"trade_date": ["a", "c"], "instrument_id": "index", "close": [10, 20]})
    _, returns = price_returns(rows, list("abc"), ["index"])
    assert returns.isna().all().all()
