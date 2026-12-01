"""Bar-based price/amount statistics observable before the execution window."""

import numpy as np
import pandas as pd

PATH_NAMES = [
    "path_realized_vol",
    "path_skew",
    "path_kurtosis",
    "path_up_variance_share",
    "path_up_amount_share",
    "path_late_return",
    "path_last30_return",
    "path_late_amount_share",
    "path_lastbar_return",
    "path_lastbar_amount_share",
    "path_efficiency",
    "path_amihud",
    "path_signed_amount_share",
    "path_trade_coverage",
]
KEYS = ["security_id", "instrument_id", "trade_date"]


def path_fields(frame):
    frame = frame.sort_values("timestamp", kind="stable").copy()
    quote = frame.quote_valid.eq(True).fillna(False)
    for c in ["open", "high", "low", "close"]:
        quote &= np.isfinite(frame[c]) & frame[c].gt(0)
    quote &= frame.high.ge(frame[["open", "close"]].max(axis=1)) & frame.low.le(
        frame[["open", "close"]].min(axis=1)
    )
    traded = (
        quote
        & frame.trades_valid.eq(True).fillna(False)
        & np.isfinite(frame.shares)
        & frame.shares.ge(0)
        & np.isfinite(frame.amount)
        & frame.amount.ge(0)
    )
    frame.loc[~quote, ["open", "high", "low", "close"]] = np.nan
    frame.loc[~traded, ["shares", "amount"]] = np.nan
    grouped = frame.groupby(KEYS, sort=False)
    prev = grouped.close.shift()
    initial = grouped.cumcount().eq(0)
    prev = prev.where(~initial, frame.open)
    r = np.log(frame.close / prev)
    frame["r2"], frame["r3"], frame["r4"] = r * r, r * r * r, r**4
    frame["absr"] = r.abs()
    frame["up_r2"] = (r * r).where(r > 0, 0).where(r.notna())
    frame["r_n"] = r.notna().astype(int)
    frame["up_amount"] = frame.amount.where(frame.close > frame.open, 0).where(traded)
    frame["signed_amount"] = frame.amount * np.sign(r)
    hh, mm = frame.timestamp.dt.hour, frame.timestamp.dt.minute
    frame["pre1400"] = frame.close.where((hh < 14) | ((hh == 14) & (mm == 0)))
    frame["pre1415"] = frame.close.where((hh < 14) | ((hh == 14) & (mm <= 15)))
    frame["late_amount"] = frame.amount.where(hh >= 14, 0).where(traded)
    frame["lastbody"] = frame.close / frame.open - 1
    frame["validtrade"] = traded.astype(int)
    grouped = frame.groupby(KEYS, sort=False)
    moments = grouped[
        [
            "r2",
            "r3",
            "r4",
            "absr",
            "up_r2",
            "r_n",
            "up_amount",
            "signed_amount",
            "late_amount",
            "amount",
            "validtrade",
        ]
    ].sum(min_count=1)
    prices = grouped.agg(
        first_open=("open", "first"),
        last_close=("close", "last"),
        pre1400=("pre1400", "last"),
        pre1415=("pre1415", "last"),
        lastbody=("lastbody", "last"),
        last_amount=("amount", "last"),
    )

    def ratio(a, b):
        return a / b.where(np.isfinite(b) & b.gt(0))

    out = pd.DataFrame(index=moments.index)
    out["path_realized_vol"] = np.sqrt(moments.r2)
    out["path_skew"] = ratio(np.sqrt(moments.r_n) * moments.r3, moments.r2**1.5)
    out["path_kurtosis"] = ratio(moments.r_n * moments.r4, moments.r2**2)
    out["path_up_variance_share"] = ratio(moments.up_r2, moments.r2)
    out["path_up_amount_share"] = ratio(moments.up_amount, moments.amount)
    out["path_late_return"] = ratio(prices.last_close, prices.pre1400) - 1
    out["path_last30_return"] = ratio(prices.last_close, prices.pre1415) - 1
    out["path_late_amount_share"] = ratio(moments.late_amount, moments.amount)
    out["path_lastbar_return"] = prices.lastbody
    out["path_lastbar_amount_share"] = ratio(prices.last_amount, moments.amount)
    out["path_efficiency"] = ratio(
        abs(np.log(prices.last_close / prices.first_open)), moments.absr
    )
    out["path_amihud"] = ratio(moments.absr, moments.amount / 1e6)
    out["path_signed_amount_share"] = ratio(moments.signed_amount, moments.amount)
    out["path_trade_coverage"] = moments.validtrade / 45
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.reset_index()
