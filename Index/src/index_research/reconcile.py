"""Build an explicit raw/valuation patch; missing bars never become fake OHLC."""

import numpy as np
import pandas as pd


def security_end_dates(master):
    """A code change does not terminate its stable security; reused codes stay separate."""
    result = {}
    for sid, g in master.groupby("security_id"):
        ongoing = g.currently_listed.astype(str).eq("True").any()
        dates = pd.to_datetime(g.delisting_date, errors="coerce")
        result[sid] = pd.NaT if ongoing else dates.max()
    return pd.Series(result, dtype="datetime64[ns]")


def reference_patch(raw, calendar, security_id, instrument_id, halt_days=()):
    raw = raw.copy()
    raw.trade_date = pd.to_datetime(raw.trade_date)
    raw = raw.set_index("trade_date", verify_integrity=True)
    halt_days = set(pd.to_datetime(list(halt_days)))
    previous = None
    scale = 1.0
    rows = []
    for day in pd.DatetimeIndex(calendar):
        if day in raw.index:
            r = raw.loc[day]
            close = float(r.close)
            reference = float(r.pre_close)
            if (
                not np.isfinite(close)
                or close <= 0
                or not np.isfinite(reference)
                or reference <= 0
            ):
                raise ValueError(
                    "Positive quote and independently supplied reference required"
                )
            if previous is not None:
                scale *= previous / reference
            row = {
                k: float(r[k])
                for k in [
                    "open",
                    "high",
                    "low",
                    "close",
                    "pre_close",
                    "volume",
                    "amount",
                ]
            }
            row.update(
                observed_trade=bool(r.volume > 0),
                trade_status=1,
                trading_state="normal",
                adjustment_status="verified_quote_reconstruction",
                reference_proxy_return=close / reference - 1,
            )
        elif day in halt_days and previous is not None:
            close = previous
            row = dict(
                open=np.nan,
                high=np.nan,
                low=np.nan,
                close=np.nan,
                pre_close=previous,
                volume=0.0,
                amount=0.0,
                observed_trade=False,
                trade_status=0,
                trading_state="suspended",
                adjustment_status="notice_halt_carried_valuation",
                reference_proxy_return=0.0,
            )
        else:
            raise ValueError(f"Unexplained missing bar {instrument_id} {day}")
        row.update(
            security_id=security_id,
            instrument_id=instrument_id,
            trade_date=day,
            mark_close=close,
            adjustment_segment=1,
            adjustment_scale=scale,
            is_st=0.0,
            adjustment_method="cached_reference_factor_end_normalized",
        )
        rows.append(row)
        previous = close
    q = pd.DataFrame(rows)
    q["qfq_factor"] = q.adjustment_scale / q.adjustment_scale.iloc[-1]
    for key in ["open", "high", "low", "close", "mark_close"]:
        q["qfq_" + key] = q[key] * q.qfq_factor
    return q
