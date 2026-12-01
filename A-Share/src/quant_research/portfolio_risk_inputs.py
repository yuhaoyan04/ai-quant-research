"""Read strictly historical stock risk and liquidity estimates by signal date."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class RiskInputs:
    dates: np.ndarray
    names: pd.Index
    sigma: np.ndarray
    beta: np.ndarray
    residual: np.ndarray
    market_variance: np.ndarray
    adv: np.ndarray

    def at(self, signal, names):
        row = np.searchsorted(self.dates, np.datetime64(signal), side="right") - 1
        if row < 60:
            raise ValueError("Insufficient pre-signal risk history")
        ix = self.names.get_indexer(names)
        valid = ix >= 0
        take = np.maximum(ix, 0)
        out = {
            key: getattr(self, key)[row, take].astype(float).copy()
            for key in ["sigma", "beta", "residual", "adv"]
        }
        for key, default in [
            ("sigma", 0.03),
            ("beta", 1.0),
            ("residual", 0.0009),
            ("adv", 0.0),
        ]:
            bad = ~valid | ~np.isfinite(out[key])
            out[key][bad] = default
        out["market_variance"] = float(self.market_variance[row])
        out["source_date"] = self.dates[row]
        if not np.isfinite(out["market_variance"]):
            raise ValueError("Missing historical market variance")
        return out


def read_risk_inputs(path):
    a = np.load(path)
    return RiskInputs(
        a["dates"],
        pd.Index(a["names"]),
        a["sigma"],
        a["beta"],
        a["residual"],
        a["market_variance"],
        a["adv"],
    )
