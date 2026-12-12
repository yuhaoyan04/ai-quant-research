"""A float32 forecast file must follow the legacy float64 scoring calculation."""
import json
import sys
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quant_research.strict_integrity import sha256
import replay_research_v81 as replay


def test_forecast_entry_uses_float64_before_rank_normalization(tmp_path, monkeypatch):
    names = list("ABCDEFG")
    day = date(2020, 1, 2)
    columns = ["earnings_yield_ttm", "book_to_price_mrq", "sales_yield_ttm", "roe_proxy",
               "net_cashflow_to_earnings_proxy", "volatility_60d", "downside_volatility_60d",
               "market_residual_vol_60d", "market_beta_60d"]
    features = dict(names=columns, rank=np.zeros((7, len(columns))))
    monkeypatch.setattr(replay, "B", tmp_path)
    monkeypatch.setitem(sys.modules, "research_end_to_end_v51",
                        SimpleNamespace(context=lambda: dict(keys=pd.DataFrame(dict(security_id=names)))))
    monkeypatch.setitem(sys.modules, "replay_end_to_end_v51",
                        SimpleNamespace(CTX=dict(slices={day: slice(0, 7)})))
    monkeypatch.setitem(sys.modules, "strategy_signals_v63", SimpleNamespace(features=lambda day: features))
    permutations = [np.arange(7), np.array([2, 0, 1, 4, 3, 6, 5])]
    for family, values in zip(["rf", "extratrees"], permutations, strict=True):
        folder = tmp_path / "fits" / f"close5d_2020_{family}_d12"
        folder.mkdir(parents=True)
        np.save(folder / "prediction.npy", values.astype("float32"))
        record = dict(first=0, files={"prediction.npy": sha256(folder / "prediction.npy")})
        (folder / "receipt.json").write_text(json.dumps(record))
    result = dict(replay.predictions(dict(label="close5d", depth=12, cut="2020-01-01"))[day])
    expected = .2 * np.mean([2 * values.astype("float64") / 6 - 1 for values in permutations], axis=0)
    np.testing.assert_array_equal([result[name] for name in names], expected)
