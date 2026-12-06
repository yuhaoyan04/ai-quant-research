"""Research minute view with an explicit, contemporaneous bar-quality contract.

Do not infer a replacement price from the official close or a future daily
range. Preserve source fields; invalid adjusted prices/returns remain missing.
"""
import numpy as np
import pandas as pd
from quant_research.audited_minute_view import AuditedMinuteView


def validate_bars(frame):
    f=frame.copy().sort_values(["security_id","timestamp"])
    f["prior_quote_valid"]=f.quote_valid.fillna(False).astype(bool)
    f["prior_trades_valid"]=f.trades_valid.fillna(False).astype(bool)
    p=f[["open","high","low","close"]]
    geometry=(np.isfinite(p).all(axis=1)&p.gt(0).all(axis=1)
        &f.high.add(.00001).ge(p.max(axis=1))&f.low.sub(.00001).le(p.min(axis=1)))
    clock=f.timestamp.dt.minute.mod(5).eq(0)&f.timestamp.dt.second.eq(0)&f.timestamp.dt.normalize().eq(f.trade_date)
    ambiguous=f.duplicated(["security_id","timestamp"],keep=False)
    quantity=np.isfinite(f.shares)&np.isfinite(f.amount)&f.shares.gt(0)&f.amount.gt(0)
    vwap=f.amount/f.shares.where(quantity)
    f["quote_valid"]=f.prior_quote_valid&geometry&clock&~ambiguous
    f["trades_valid"]=(f.prior_trades_valid&f.quote_valid&quantity
        &vwap.ge(f.low-.010001)&vwap.le(f.high+.010001))
    f["price_quality_invalid"]=~geometry|~clock|ambiguous
    f["quantity_quality_invalid"]=~np.isfinite(f.shares)|~np.isfinite(f.amount)|f.shares.lt(0)|f.amount.lt(0)
    for name in ("open","high","low","close"):
        f["qfq_"+name]=(f[name]*f.qfq_multiplier).where(f.quote_valid)
    same=f.security_id.eq(f.security_id.shift())&f.timestamp.diff().eq(pd.Timedelta(minutes=5))
    f["return_5m"]=(f.qfq_close/f.qfq_close.shift()-1).where(same&f.quote_valid&f.quote_valid.shift().eq(True))
    f["execution_qfq_vwap"]=(vwap*f.qfq_multiplier).where(f.trades_valid)
    return f


class FullMarketMinuteView(AuditedMinuteView):
    def day(self,instrument,day):
        return validate_bars(super().day(instrument,day))
