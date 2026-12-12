"""Point-in-time front-adjusted OHLC using only actions through the requested day."""
import numpy as np
import pandas as pd


def asof_prices(history, asof):
    required = ["security_id", "trade_date", "qfq_segment_start_session", "qfq_log_scale",
                "observed_trade", "open", "high", "low", "close"]
    f = history[required].loc[history.trade_date.le(pd.Timestamp(asof)) & history.observed_trade].copy()
    if f.empty or f.duplicated(["security_id", "trade_date"]).any():
        raise ValueError("Empty or ambiguous as-of history")
    f = f.sort_values(["security_id", "trade_date"])
    scale = f.qfq_log_scale
    if not np.isfinite(scale).all():
        raise ValueError("Invalid adjustment scale")
    anchor = f.groupby(["security_id", "qfq_segment_start_session"], sort=False).qfq_log_scale.transform("last")
    multiplier = np.exp(scale - anchor)
    for field in ["open", "high", "low", "close"]:
        f["adjusted_" + field] = f[field] * multiplier
        f["causal_" + field] = f[field] * np.exp(scale)
    f["asof"] = pd.Timestamp(asof)
    return f


def minute_prices_asof(view, instrument, day, asof):
    """Read validated raw bars and re-anchor their daily coefficient at asof close."""
    if pd.Timestamp(day) > pd.Timestamp(asof):
        raise ValueError("Minute date is after the requested cutoff")
    history = pd.read_parquet(view.root / "history.parquet",
                              filters=[("instrument_id", "=", instrument),
                                       ("trade_date", "<=", pd.Timestamp(asof))])
    daily = asof_prices(history, asof)
    selected = daily.loc[daily.trade_date.eq(pd.Timestamp(day))]
    if len(selected) != 1:
        raise ValueError("Missing or ambiguous daily adjustment")
    row = selected.iloc[0]
    bars = view.day(instrument, day).copy()
    bars["qfq_multiplier"] = row.adjusted_close / row.close
    from .full_market_minute_view import validate_bars
    return validate_bars(bars)
