"""Dimensionless trailing-only candidates; selected Qlib ideas, explicitly adapted."""
import numpy as np
import pandas as pd
from quant_research.rich_factor_library import Windows, divide

def calculate(frame, reference=False):
    w = Windows(reference)
    c = frame.close.to_numpy(float) * np.exp(frame.qfq_log_scale.to_numpy() - frame.qfq_log_scale.iloc[0])
    o = frame.open.to_numpy(float) * np.exp(frame.qfq_log_scale.to_numpy() - frame.qfq_log_scale.iloc[0])
    h = frame.high.to_numpy(float) * np.exp(frame.qfq_log_scale.to_numpy() - frame.qfq_log_scale.iloc[0])
    l = frame.low.to_numpy(float) * np.exp(frame.qfq_log_scale.to_numpy() - frame.qfq_log_scale.iloc[0])
    lc = np.log(c)
    lag = lambda x: np.r_[np.nan, x[:-1]]
    r, gap, intra = lc - lag(lc), np.log(o) - lag(lc), np.log(c / o)
    a = frame.amount.to_numpy(float)
    out, catalog = {}, []
    def emit(stem, n, values, family, formula):
        name = f"{stem}_{n}d"
        out[name] = values
        catalog.append(dict(name=name, family=family, formula=formula, lookback_observations=n+1,
            status="computed", origin="v82", availability="signal close, execution next session",
            required_fields=["OHLC", "QFQ", "amount"], interpretation="Own dimensionless adaptation; not an exact Alpha158 reproduction"))
    for n in (20, 60, 120):
        mean = lambda x: w.stat(x, n, "mean")
        total = lambda x: w.stat(x, n, "sum")
        sd = lambda x: w.stat(x, n, "std")
        # Current point's midrank against *previous* window observations, ties explicit.
        rank = w.apply(lc, n, lambda z: ((z[:, :-1] < z[:, -1:]).sum(1) + .5*(z[:, :-1] == z[:, -1:]).sum(1))/(n-1))
        emit("ts_price_percentile", n, rank, "technical", f"(#past C<C_t+0.5*#past C=C_t)/({n}-1)")
        emit("high_recency", n, w.apply(h, n, lambda z: 1-np.argmax(z[:, ::-1], axis=1)/(n-1)),
             "technical", f"1-age(most recent maximum H in {n})/({n}-1)")
        emit("low_recency", n, w.apply(l, n, lambda z: 1-np.argmin(z[:, ::-1], axis=1)/(n-1)),
             "technical", f"1-age(most recent minimum L in {n})/({n}-1)")
        x = np.arange(n) - (n-1)/2
        slope = w.apply(lc, n, lambda z: (z @ x)/(x @ x))
        emit("trend_endpoint_residual", n, divide(lc-mean(lc)-slope*(n-1)/2, sd(lc)),
             "reversal", f"(log(C_t)-OLS fitted last logC)/std0_{n}(logC)")
        valid = np.isfinite(r)
        upa, dna = np.where(valid, np.where(r>0, a, 0), np.nan), np.where(valid, np.where(r<0, a, 0), np.nan)
        upr, dnr = np.where(valid, np.where(r>0, r*a, 0), np.nan), np.where(valid, np.where(r<0, r*a, 0), np.nan)
        emit("liquidity_conditional_return", n, divide(total(upr), total(upa)) + divide(total(dnr),total(dna)),
             "liquidity", f"amount-weighted mean positive logret + amount-weighted mean negative logret, window {n}")
        emit("return_tail_asymmetry", n,
             w.apply(r, n, lambda z: np.quantile(z,.9,axis=1)+np.quantile(z,.1,axis=1)-2*np.median(z,axis=1)),
             "risk", f"q90(logret)+q10(logret)-2*median(logret), {n}")
        emit("gap_intraday_regression_beta", n, divide(w.cov(intra, gap, n), sd(gap)**2),
             "reversal", f"cov0_{n}(log(C/O),log(O/Cprev))/var0_{n}(log(O/Cprev))")
        emit("gap_reversal_notional", n, -divide(total(gap*intra*a), total(a)),
             "reversal", f"-sum_{n}(log(O/Cprev)*log(C/O)*amount)/sum_{n}(amount)")
    result = pd.DataFrame(out)
    result.attrs["catalog"] = catalog
    return result
