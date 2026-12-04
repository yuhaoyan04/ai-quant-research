"""One market-calendar clock for label endpoints and scheduled holding lives."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HoldingTimeline:
    signal: int
    horizon: int

    def __post_init__(self):
        if self.signal < 0 or self.horizon < 1:
            raise ValueError("Expected a signal session and positive holding horizon")

    @property
    def entry(self):
        return self.signal + 1

    @property
    def exit(self):
        return self.entry + self.horizon

    @property
    def known(self):
        return self.exit + 1


def scheduled_returns(frame, calendar, *, end_exclusive="2025-01-01", horizons=(1, 5)):
    """Compute exact calendar endpoints, never shift over missing security rows.

    All price columns share one within-segment adjusted scale. `close` is the
    observed 14:55 transaction close; `official_close` is the EOD NAV mark.
    Opening labels use official opening prices; these do not certify auction fills.
    Missing/invalid prices or a segment break yield NaN, never a filled target.
    """
    f = frame.copy().reset_index(drop=True)
    f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    days = pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values()
    if days.has_duplicates or f.duplicated(["security_id", "trade_date"]).any():
        raise ValueError("Duplicate calendar or security date")
    if f.trade_date.ge(pd.Timestamp(end_exclusive)).any():
        raise ValueError("Reserved outcomes cannot enter label construction")
    days = days[days < pd.Timestamp(end_exclusive)]
    ix = days.get_indexer(f.trade_date)
    if (ix < 0).any():
        raise ValueError("A source date is outside the market calendar")
    lookup = f.set_index(["security_id", "trade_date"])
    out = f[["security_id", "trade_date"]].copy()

    def dates(offset):
        positions = ix + offset
        result = np.full(len(f), np.datetime64("NaT", "ns"))
        good = (positions >= 0) & (positions < len(days))
        result[good] = days.to_numpy()[positions[good]]
        return result

    def at(offset):
        keys = pd.MultiIndex.from_arrays(
            [f.security_id, dates(offset)], names=lookup.index.names
        )
        return lookup.reindex(keys).reset_index(drop=True)

    entry = at(1)
    out["entry_date"] = dates(1)
    signal_valid = f.observed_trade.to_numpy(dtype=bool)
    for h in horizons:
        if h < 1:
            raise ValueError("Positive horizons only")
        exit = at(h + 1)
        out[f"exit{h}d_date"] = dates(h + 1)
        out[f"label{h}d_known_date"] = dates(h + 2)
        same = (
            entry.segment.notna().to_numpy() & entry.segment.eq(exit.segment).to_numpy()
        )
        observed = entry.observed_trade.fillna(False).to_numpy(
            dtype=bool
        ) & exit.observed_trade.fillna(False).to_numpy(dtype=bool)
        for name in ["open", "close", "vwap"]:
            a, b = entry[name].to_numpy(float), exit[name].to_numpy(float)
            valid = (
                signal_valid
                & same
                & observed
                & np.isfinite(a)
                & np.isfinite(b)
                & (a > 0)
                & (b > 0)
                & ~pd.isna(dates(h + 2))
            )
            out[f"{name}{h}d"] = (
                np.divide(b, a, out=np.full(len(f), np.nan), where=valid) - 1
            )
    # These diagnostics are contemporaneous price decomposition, not targets.
    previous = at(-1)
    same = (
        previous.segment.notna().to_numpy() & previous.segment.eq(f.segment).to_numpy()
    )
    a, b = previous.official_close.to_numpy(float), f.open.to_numpy(float)
    valid = same & signal_valid & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    out["close_to_open"] = np.divide(b, a, out=np.full(len(f), np.nan), where=valid) - 1
    a, b = f.open.to_numpy(float), f.official_close.to_numpy(float)
    valid = signal_valid & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    out["open_to_close"] = np.divide(b, a, out=np.full(len(f), np.nan), where=valid) - 1
    return out
