"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def price_limit_fraction(rows, trade_date):
    code = rows["instrument_id"].fillna("").astype(str)
    star = code.str.startswith(("sh.688", "sh.689")).to_numpy()
    chinext = code.str.startswith("sz.30").to_numpy() & (
        str(trade_date)[:10] >= "2020-08-24"
    )
    return np.where(star | chinext, 0.20, np.where(rows["is_st"].eq(1), 0.05, 0.10))


def daily_market(rows, ids):
    q = rows.set_index("security_id", verify_integrity=True).reindex(ids)
    r = q.reference_proxy_return.to_numpy(float)
    missing = ~np.isfinite(r)
    eligible = (
        q.execution_eligible.astype("boolean").fillna(False).to_numpy(bool)
        & q.is_st.notna().to_numpy()
    )
    q["is_st"] = q.is_st.fillna(0)
    op, cl = q.open.to_numpy(float), q.close.to_numpy(float)
    ref = q.pre_close.to_numpy(float)
    split = eligible & np.isfinite(r) & (op > 0) & (cl > 0)
    intra = np.divide(cl, op, out=np.ones(len(q)), where=split)
    gross = 1 + np.nan_to_num(r, nan=0.0)
    over = gross / intra
    lim = price_limit_fraction(q, rows.trade_date.iat[0])
    up = np.floor(ref * (1 + lim) * 100 + 0.5 + 1e-9) / 100
    down = np.floor(ref * (1 - lim) * 100 + 0.5 + 1e-9) / 100
    buy = split & (op < up - 1e-8)
    sell = split & (op > down + 1e-8)
    # Volume is exchange shares, explicitly audited as such in the source release.
    observed_capacity = np.nan_to_num(
        q.modeled_volume_capacity.to_numpy(float) * op * 0.05, nan=0.0
    )
    return over, intra, buy, sell, observed_capacity, missing


MARKET_COLUMNS = [
    "trade_date",
    "security_id",
    "instrument_id",
    "available_date",
    "adjustment_segment",
    "reference_proxy_return",
    "amount",
    "execution_eligible",
    "open",
    "close",
    "pre_close",
    "is_st",
    "modeled_volume_capacity",
]


class Market:
    def __init__(self, root, ids, years, keep_from=None):
        self.ids = pd.Index(sorted(ids))
        frames = []
        for year in years:
            path = root / f"year={year}/data.parquet"
            cols = MARKET_COLUMNS
            if keep_from is not None and str(year) < keep_from[:4]:
                cols = [
                    "trade_date",
                    "security_id",
                    "available_date",
                    "adjustment_segment",
                    "reference_proxy_return",
                    "amount",
                ]
            q = pq.ParquetFile(path).read(columns=cols).to_pandas()
            q = q.loc[q.security_id.isin(self.ids)].copy()
            q.trade_date = q.trade_date.astype(str)
            q.available_date = q.available_date.astype(str)
            if not q.trade_date.str.startswith(str(year)).all():
                raise ValueError(path)
            frames.append(q)
        data = pd.concat(frames, ignore_index=True)
        self.calendar = pd.Index(sorted(data.trade_date.unique()))
        next_day = dict(zip(self.calendar[:-1], self.calendar[1:]))
        known = data.available_date.le(data.trade_date.map(next_day).fillna(""))

        def past(key):
            return (
                data.assign(value=data[key].where(known))
                .pivot(index="trade_date", columns="security_id", values="value")
                .reindex(columns=self.ids)
            )

        self.adv = past("amount").rolling(20, min_periods=20).mean().fillna(0)
        segment = past("adjustment_segment")
        self.vol = (
            past("reference_proxy_return")
            .rolling(60, min_periods=60)
            .std()
            .where(segment.eq(segment.shift(60)))
        )
        if keep_from is not None:
            data = data.loc[data.trade_date.ge(keep_from)]
            self.adv = self.adv.loc[keep_from:]
            self.vol = self.vol.loc[keep_from:]
        self.days = {
            day: frame.set_index("security_id", verify_integrity=True)
            for day, frame in data.groupby("trade_date")
        }

    def opening(self, day):
        quote = self.days[day]
        over, intra, buy, sell, cap, missing = daily_market(
            quote.reset_index(), self.ids
        )
        return over, intra, buy, sell, cap, missing

    def execution(self, stamp, cap):
        adv = self.adv.loc[stamp].to_numpy(float)
        vol = self.vol.loc[stamp].to_numpy(float)
        previous = self.days[stamp].reindex(self.ids)
        locked = ~(
            previous.execution_eligible.astype("boolean").fillna(False).to_numpy(bool)
            & previous.is_st.notna().to_numpy()
        )
        return (
            adv,
            vol,
            np.minimum(0.05 * adv, cap),
            locked | ~np.isfinite(vol) | ~np.isfinite(adv) | (adv <= 0),
        )
