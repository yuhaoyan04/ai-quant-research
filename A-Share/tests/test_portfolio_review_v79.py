import numpy as np
import pandas as pd

import strategy_signals_v63 as production
from portfolio_review_v79 import independent_sigma


def test_production_risk_input_ignores_later_sessions(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=100)
    frame = pd.DataFrame({"trade_date": dates.strftime("%Y-%m-%d"), "pre_close": 100.,
                          "close": 100. + np.sin(np.arange(len(dates)))})
    day = dates[70]
    expected = independent_sigma(frame, day.strftime("%Y-%m-%d"))
    for change in (1, 4):
        source = frame.copy()
        source.loc[source.trade_date.gt(day.strftime("%Y-%m-%d")), "close"] *= change
        monkeypatch.setattr(pd, "read_parquet", lambda *args, **kwargs: source.copy())
        monkeypatch.setattr(production, "MARKET_SIGMA", None)
        np.testing.assert_allclose(production.market_sigma(day.date()), expected, rtol=1e-13)
