"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field

PRIOR, MINIMUM, LOOKBACK, HORIZON = 26, 13, 364, 20


def mature_scale(windows, trade_date, risk_date, arm, strict=False):
    cutoff = str((pd.Timestamp(trade_date) - pd.Timedelta(days=LOOKBACK)).date())
    available = "strict_available" if strict else "proxy_available"
    q = windows.loc[
        windows.source_arm.eq(arm)
        & windows.source_decision_date.ge(cutoff)
        & windows.source_decision_date.lt(trade_date)
        & windows[available]
        & windows.label_available_date.ne("")
        & windows.label_available_date.lt(trade_date)
        & windows.label_end.lt(risk_date)
    ]
    n = len(q)
    vf = float(q.forecast_variance.sum())
    vr = float(q.realized_variance_proxy.sum())
    ratio = vr / vf if n else 1.0
    k = (PRIOR + n * ratio) / (PRIOR + n) if n >= MINIMUM else 1.0
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Nonpositive/nonfinite variance scale")
    return dict(
        trade_date=trade_date,
        source_arm=arm,
        risk_date=risk_date,
        k=k,
        n=n,
        train_n=n,
        warmup=n < MINIMUM,
        sumVr=vr,
        sumVf=vf,
        pooled_variance_ratio=ratio,
        last_label_end=str(q.label_end.max()) if n else "",
        last_available_date=str(q.label_available_date.max()) if n else "",
        last_source_decision_date=str(q.source_decision_date.max()) if n else "",
        training_windows_with_unknown_legs=int(q.unknown_leg_days.gt(0).sum()),
        training_unknown_abs_weight_day_sum=float(q.unknown_abs_weight_day_sum.sum()),
    )


def scale_arrays(root, d, k):
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Invalid scale")
    return (root, d) if k == 1.0 else (root * np.sqrt(k), d * k)


HALVES = [20, 60]


def estimate_fast(labels, calendar, day, risk_date, arm, half_life, slow_k):
    if half_life not in HALVES:
        raise ValueError("Only prespecified half-lives")
    rp = calendar.get_loc(risk_date)
    left = max(0, rp - 252)
    candidates = calendar[left:rp]
    positions = {d: i for i, d in enumerate(calendar)}
    q = labels.loc[
        labels.source_arm.eq(arm)
        & labels.label_day.isin(candidates)
        & labels.proxy_available
        & labels.label_known_date.ne("")
        & labels.label_known_date.lt(day)
    ]
    n = len(q)
    mu = vr = vp = rho = np.nan
    eff = 0.0
    sq = 0.0
    fast_available = False
    if n:
        ages = np.array([rp - 1 - positions[d] for d in q.label_day], dtype=float)
        weights = np.exp2(-ages / half_life)
        weights /= weights.sum()
        sq = float(weights @ weights)
        eff = 1 / sq
        z = q.z_proxy.to_numpy()
        vf = q.raw_forecast_variance.to_numpy()
        mu = float(weights @ z)
        vp = float(weights @ vf)
        if 1 - sq > 0:
            vr = float(weights @ ((z - mu) ** 2) / (1 - sq))
        if n >= 60 and np.isfinite(vr) and vr > 0 and np.isfinite(vp) and vp > 0:
            rho = vr / vp
            fast_available = bool(np.isfinite(rho) and rho > 0)
    effective = max(float(slow_k), float(rho)) if fast_available else float(slow_k)
    return dict(
        trade_date=day,
        source_arm=arm,
        half_life=half_life,
        variant=arm + "_fast" + str(half_life),
        risk_date=risk_date,
        slow_k=float(slow_k),
        fast_ratio=rho,
        effective_k=effective,
        n=n,
        n_eff=eff,
        sum_w_squared=sq,
        weighted_mean_z=mu,
        v_real=vr,
        v_pred=vp,
        warmup=n < 60,
        fast_available=fast_available,
        floor_active=bool(not fast_available or rho <= slow_k),
        candidate_label_start=str(candidates[0]) if len(candidates) else "",
        candidate_label_end=str(candidates[-1]) if len(candidates) else "",
        last_label_day=str(q.label_day.max()) if n else "",
        last_known_date=str(q.label_known_date.max()) if n else "",
        first_used_label_day=str(q.label_day.min()) if n else "",
        used_labels_with_unknown_legs=int(q.unknown_legs.gt(0).sum()),
    )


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
    if day <= book.day:
        raise ValueError(
            "A book only observes sessions strictly following its decision"
        )
    q = quotes.reindex(book.ids)
    present = book.ids.isin(quotes.index)
    returns = q.reference_proxy_return.to_numpy(dtype=float)
    available = q.available_date.fillna("").astype(str).to_numpy()
    bad = present & (~np.isfinite(returns) | (returns <= -1))
    adopted = present & ~bad
    no_time = adopted & np.isin(available, ["", "NaT"])
    unknown = ~present
    weights = book.active
    receipt = max(available[adopted & ~no_time], default="")
    known = max(next_session, receipt) if next_session else ""
    value = (
        float(weights @ np.where(unknown, 0.0, returns)) if not bad.any() else np.nan
    )
    return dict(
        source_arm=book.arm,
        source_decision_date=book.day,
        source_risk_date=book.risk_date,
        label_day=day,
        z_proxy=value,
        raw_forecast_variance=book.vf,
        label_known_date=known,
        proxy_available=bool(
            known and known <= last and not (bad.any() or no_time.any())
        ),
        strict_available=bool(
            known
            and known <= last
            and not (bad.any() or no_time.any() or unknown.any())
        ),
        unknown_legs=int(unknown.sum()),
        unknown_abs_weight=float(np.abs(weights[unknown]).sum()),
        unknown_signed_weight=float(weights[unknown].sum()),
        invalid_existing_row_legs=int(bad.sum()),
        missing_availability_legs=int(no_time.sum()),
        maximum_adopted_quote_available_date=receipt,
    )


class Feedback:
    def __init__(self, calendar, daily, windows, live_books, last):
        self.calendar = pd.Index(calendar)
        self.last = last
        self.daily = list(daily)
        self.windows = list(windows)
        self.books = list(live_books)
        self.latest = {}
        for book in sorted(self.books, key=lambda b: b.day):
            self.latest[book.arm] = book

    def add(self, book):
        old = self.latest.get(book.arm)
        if old is not None and old.day >= book.day:
            raise ValueError("Unordered reference-book decisions")
        self.latest[book.arm] = book
        self.books.append(book)

    def close(self, day, quotes, append_daily=True):
        i = self.calendar.get_loc(day)
        after = self.calendar[i + 1] if i + 1 < len(self.calendar) else ""
        cache = {}
        for book in self.books:
            if book.day >= day or len(book.observations) >= 20:
                continue
            sample = observe(book, quotes, day, after, self.last)
            cache[(book.arm, book.day)] = sample
            book.observations.append(sample)
            if len(book.observations) == 20:
                obs = book.observations
                z = np.array([r["z_proxy"] for r in obs])
                vr = float(z.var(ddof=1))
                known = max(r["label_known_date"] for r in obs) if after else ""
                ok = (
                    all(r["proxy_available"] for r in obs)
                    and bool(known)
                    and np.isfinite(vr)
                    and vr > 0
                )
                self.windows.append(
                    dict(
                        source_arm=book.arm,
                        source_decision_date=book.day,
                        source_risk_date=book.risk_date,
                        label_start=obs[0]["label_day"],
                        label_end=day,
                        label_available_date=known,
                        forecast_variance=book.vf,
                        realized_variance_proxy=vr,
                        proxy_available=ok,
                        strict_available=ok and all(r["strict_available"] for r in obs),
                        unknown_leg_days=sum(r["unknown_legs"] for r in obs),
                        unknown_abs_weight_day_sum=sum(
                            r["unknown_abs_weight"] for r in obs
                        ),
                    )
                )
        if append_daily:
            for book in self.latest.values():
                if book.day >= day:
                    raise ValueError(
                        "Publish new books after recording the daily label"
                    )
                r = cache.get((book.arm, book.day))
                self.daily.append(
                    r if r is not None else observe(book, quotes, day, after, self.last)
                )
        self.books = [b for b in self.books if len(b.observations) < 20]

    def scales(self, day, risk_date):
        # Records entered late on the prior session still respect their own known date.
        slow_rows = pd.DataFrame(self.windows)
        fast_rows = pd.DataFrame(self.daily)
        result = {}
        for arm in self.latest:
            slow = mature_scale(slow_rows, day, risk_date, arm)
            fast = estimate_fast(
                fast_rows, self.calendar, day, risk_date, arm, 20, slow["k"]
            )
            result[arm] = {
                **fast,
                "slow_n": slow["n"],
                "slow_last_known": slow["last_available_date"],
                "slow_last_end": slow["last_label_end"],
                "slow_sum_vr": slow["sumVr"],
                "slow_sum_vf": slow["sumVf"],
            }
        return result
