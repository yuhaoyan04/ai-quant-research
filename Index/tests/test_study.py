import numpy as np
import pandas as pd
import pytest
from index_research.study import balanced_recency


def test_recency_balances_each_date_and_never_reads_the_future():
    days = pd.Series(["2016-01-04", "2016-01-04", "2019-12-30"])
    w = balanced_recency(days, "2020-01-01")
    assert np.isclose(w.mean(), 1) and w[-1] > 2 * w[0]
    assert w[0] == w[1]
    with pytest.raises(ValueError):
        balanced_recency(pd.Series(["2020-01-01"]), "2020-01-01")
