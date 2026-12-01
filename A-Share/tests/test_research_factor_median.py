from datetime import date
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from impute_daily_research_factors import prepare_partition


def test_daily_fill_uses_finite_same_day_donors_and_preserves_infinities_and_labels():
    first, second, third = date(2010, 1, 4), date(2010, 1, 5), date(2010, 1, 6)
    source = pa.table({
        "trade_date": [first, second, first, second, first, first, first, third, third],
        "observed_trade": [True, True, True, False, True, False, True, True, True],
        "factor": [2.0, None, 6.0, -np.inf, np.inf, None, np.nan, None, np.nan],
        "close1d": [0.01, 0.03, None, None, 0.0, None, -0.01, None, 0.02],
    })
    result, audit, fill = prepare_partition(source, ["factor"])
    assert result["factor"].to_pylist() == [2.0, 0.0, 6.0, -np.inf, np.inf, 4.0, 4.0, 0.0, 0.0]
    assert result.select(["trade_date", "observed_trade", "close1d"]).equals(
        source.select(["trade_date", "observed_trade", "close1d"])
    )
    assert audit["factor"] == {"missing": 5, "positive_infinity": 1, "negative_infinity": 1}
    assert fill["factor"]["filled"] == 5
    assert fill["factor"]["filled_with_median"] == 2
    assert fill["factor"]["filled_with_zero"] == 3
    assert fill["factor"]["missing_after"] == 0
    assert fill["factor"]["dates_without_finite_donors"] == ["2010-01-05", "2010-01-06"]


def test_daily_fill_uses_a_finite_median_for_large_finite_values():
    day = date(2010, 1, 4)
    source = pa.table({
        "trade_date": [day, day, day],
        "observed_trade": [True, True, True],
        "factor": [1.2e308, 1.6e308, None],
    })
    result, _, fill = prepare_partition(source, ["factor"])
    assert np.isclose(result["factor"][2].as_py(), 1.4e308)
    assert fill["factor"]["filled_with_median"] == 1
    assert fill["factor"]["filled_with_zero"] == 0
