"""Research-only attribution preflight. Emit missing observations and valid return counts."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT


def price_returns(rows, sessions, codes):
    """Mark both endpoints of a gap ineligible; keep the inception return undefined."""
    dates = pd.Index(sessions, name="trade_date")
    if dates.empty or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Invalid session calendar")
    if rows.empty or rows["trade_date"].isna().any() or not rows["trade_date"].isin(dates).all():
        raise ValueError("Index rows outside calendar or empty")
    prices = rows.pivot(index="trade_date", columns="instrument_id", values="close")
    if set(prices.columns) != set(codes):
        raise ValueError("Missing or unexpected index series")
    prices = prices.reindex(index=dates, columns=codes)
    valid = np.isfinite(prices) & prices.gt(0)
    returns = prices.where(valid).pct_change(fill_method=None)
    return valid, returns


def audit(root: Path = ROOT):
    source = root / "data/a_share_full"
    first, cutoff = "2010-01-01", "2025-01-01"
    codes = ["sh.000300", "sh.000852"]
    calendar = pd.read_parquet(source / "calendar.parquet", columns=["cal_date", "is_open"],
                               filters=[("cal_date", ">=", first), ("cal_date", "<", cutoff)])
    expected_days = pd.date_range(first, cutoff, inclusive="left").strftime("%Y-%m-%d")
    if not calendar.is_open.isin(["0", "1"]).all() or list(calendar.cal_date.sort_values()) != list(expected_days):
        raise ValueError("Incomplete or invalid daily market calendar")
    dates = calendar.loc[calendar.is_open.eq("1"), "cal_date"].sort_values()
    rows = pd.read_parquet(source / "benchmark_indices.parquet", columns=["trade_date", "instrument_id", "close"],
                           filters=[("trade_date", ">=", first), ("trade_date", "<", cutoff), ("instrument_id", "in", codes)])
    valid, returns = price_returns(rows, dates, codes)
    if returns.loc["2020":].isna().any().any():
        raise ValueError("Missing benchmark return within a research test window")
    result = {}
    for code in codes:
        gaps = valid.index[~valid[code]]
        result[code] = dict(invalid_or_missing_prices=len(gaps), first_gap=min(gaps, default=None),
                            last_gap=max(gaps, default=None), undefined_returns=int(returns[code].isna().sum()))
    return dict(first=dates.iloc[0], last=dates.iloc[-1], sessions=len(dates), series=result,
                paired_returns=int(returns.notna().all(axis=1).sum()),
                undefined_paired_returns_2020_2024=int(returns.loc["2020":].isna().any(axis=1).sum()))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
