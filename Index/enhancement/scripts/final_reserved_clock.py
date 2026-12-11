"""Causal variance feedback on the two frozen unscaled source portfolios."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from build_fast_shape_risk import estimate_fast
from build_shape_risk_scales import mature_scale


@dataclass
class ReferenceBook:
    day: str
    arm: str
    ids: pd.Index
    active: np.ndarray
    vf: float
    risk_date: str
    observations: list = field(default_factory=list)


def observe(book, quotes, day, next_session, last):
    # Take only the original nonzero signed positions. Distinguish absent rows
    # from existing rows whose declared economic reference is unusable.
    if day<=book.day:
        raise ValueError('A book only observes sessions strictly following its decision')
    q=quotes.reindex(book.ids)
    present=book.ids.isin(quotes.index)
    returns=q.reference_proxy_return.to_numpy(dtype=float)
    available=q.available_date.fillna('').astype(str).to_numpy()
    bad=present & (~np.isfinite(returns) | (returns<=-1))
    adopted=present & ~bad
    no_time=adopted & np.isin(available,['','NaT'])
    unknown=~present
    weights=book.active
    receipt=max(available[adopted & ~no_time],default='')
    known=max(next_session,receipt) if next_session else ''
    value=float(weights@np.where(unknown,0.,returns)) if not bad.any() else np.nan
    return dict(source_arm=book.arm,source_decision_date=book.day,source_risk_date=book.risk_date,
        label_day=day,z_proxy=value,raw_forecast_variance=book.vf,label_known_date=known,
        proxy_available=bool(known and known<=last and not (bad.any() or no_time.any())),
        strict_available=bool(known and known<=last and not (bad.any() or no_time.any() or unknown.any())),
        unknown_legs=int(unknown.sum()),unknown_abs_weight=float(np.abs(weights[unknown]).sum()),
        unknown_signed_weight=float(weights[unknown].sum()),invalid_existing_row_legs=int(bad.sum()),
        missing_availability_legs=int(no_time.sum()),maximum_adopted_quote_available_date=receipt)


class Feedback:
    def __init__(self, calendar, daily, windows, live_books, last):
        self.calendar=pd.Index(calendar)
        self.last=last
        self.daily=list(daily)
        self.windows=list(windows)
        self.books=list(live_books)
        self.latest={}
        for book in sorted(self.books,key=lambda b:b.day):
            self.latest[book.arm]=book

    def add(self, book):
        old=self.latest.get(book.arm)
        if old is not None and old.day>=book.day:
            raise ValueError('Unordered reference-book decisions')
        self.latest[book.arm]=book
        self.books.append(book)

    def close(self,day,quotes,append_daily=True):
        i=self.calendar.get_loc(day)
        after=self.calendar[i+1] if i+1<len(self.calendar) else ''
        cache={}
        for book in self.books:
            if book.day>=day or len(book.observations)>=20:continue
            sample=observe(book,quotes,day,after,self.last)
            cache[(book.arm,book.day)]=sample
            book.observations.append(sample)
            if len(book.observations)==20:
                obs=book.observations
                z=np.array([r['z_proxy'] for r in obs])
                vr=float(z.var(ddof=1))
                known=max(r['label_known_date'] for r in obs) if after else ''
                ok=all(r['proxy_available'] for r in obs) and bool(known) and np.isfinite(vr) and vr>0
                self.windows.append(dict(source_arm=book.arm,source_decision_date=book.day,source_risk_date=book.risk_date,
                    label_start=obs[0]['label_day'],label_end=day,label_available_date=known,
                    forecast_variance=book.vf,realized_variance_proxy=vr,proxy_available=ok,
                    strict_available=ok and all(r['strict_available'] for r in obs),
                    unknown_leg_days=sum(r['unknown_legs'] for r in obs),
                    unknown_abs_weight_day_sum=sum(r['unknown_abs_weight'] for r in obs)))
        if append_daily:
            for book in self.latest.values():
                if book.day>=day:raise ValueError('Publish new books after recording the daily label')
                r=cache.get((book.arm,book.day))
                self.daily.append(r if r is not None else observe(book,quotes,day,after,self.last))
        self.books=[b for b in self.books if len(b.observations)<20]

    def scales(self,day,risk_date):
        # Records entered late on the prior session still respect their own known date.
        slow_rows=pd.DataFrame(self.windows)
        fast_rows=pd.DataFrame(self.daily)
        result={}
        for arm in self.latest:
            slow=mature_scale(slow_rows,day,risk_date,arm)
            fast=estimate_fast(fast_rows,self.calendar,day,risk_date,arm,20,slow['k'])
            result[arm]={**fast,'slow_n':slow['n'],'slow_last_known':slow['last_available_date'],
                         'slow_last_end':slow['last_label_end'],'slow_sum_vr':slow['sumVr'],'slow_sum_vf':slow['sumVf']}
        return result
