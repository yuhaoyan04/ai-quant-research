"""Causal candidate factors. Raw factors are never selected or filled using outcomes."""

from functools import lru_cache
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def divide(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(
        a,
        b,
        out=np.full(a.shape, np.nan),
        where=np.isfinite(a) & np.isfinite(b) & (b != 0),
    )


def ema(x, n, alpha=None):
    """First n consecutive finite observations seed an arithmetic mean; missing resets."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    alpha = 2 / (n + 1) if alpha is None else alpha
    run = 0
    state = np.nan
    for i, v in enumerate(x):
        if not np.isfinite(v):
            run = 0
            state = np.nan
            continue
        run += 1
        if run == n:
            state = x[i - n + 1 : i + 1].mean()
        elif run > n:
            state = alpha * v + (1 - alpha) * state
        out[i] = state
    return out


class Windows:
    def __init__(self, reference=False):
        self.reference = reference

    def view(self, x, n):
        return sliding_window_view(
            np.pad(np.asarray(x, float), (n - 1, 0), constant_values=np.nan), n
        )

    def stat(self, x, n, kind, ddof=0):
        if self.reference:
            w = self.view(x, n)
            return {
                "mean": lambda: np.mean(w, axis=1),
                "sum": lambda: np.sum(w, axis=1),
                "std": lambda: np.std(w, axis=1, ddof=ddof),
                "min": lambda: np.min(w, axis=1),
                "max": lambda: np.max(w, axis=1),
                "median": lambda: np.median(w, axis=1),
            }[kind]()
        r = pd.Series(x).rolling(n, min_periods=n)
        return (r.std(ddof=ddof) if kind == "std" else getattr(r, kind)()).to_numpy()

    def corr(self, a, b, n):
        if self.reference:
            a, b = self.view(a, n), self.view(b, n)
            a = a - a.mean(axis=1)[:, None]
            b = b - b.mean(axis=1)[:, None]
            return divide(
                np.sum(a * b, axis=1),
                np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1)),
            )
        return pd.Series(a).rolling(n).corr(pd.Series(b)).clip(-1, 1).to_numpy()

    def cov(self, a, b, n):
        if self.reference:
            a, b = self.view(a, n), self.view(b, n)
            return np.mean(
                (a - a.mean(axis=1)[:, None]) * (b - b.mean(axis=1)[:, None]), axis=1
            )
        return pd.Series(a).rolling(n).cov(pd.Series(b), ddof=0).to_numpy()

    def apply(self, x, n, fn):
        z = self.view(x, n)
        result = np.asarray(fn(z), dtype=float)
        result[~np.isfinite(z).all(axis=1)] = np.nan
        return result


def calculate(frame, reference=False):
    """One sorted security / QFQ segment. n means valid trade observations, not calendar days."""
    w = Windows(reference)
    out = {}
    meta = []
    length = len(frame)
    pos = np.arange(length)
    get = lambda k: frame[k].to_numpy(dtype=float)
    lag = lambda x, n=1: np.r_[np.full(min(n, length), np.nan), x[: max(0, length - n)]]
    scale = np.exp(get("qfq_log_scale") - get("qfq_log_scale")[0])
    raw_o, raw_h, raw_l, raw_c = (get(k) for k in ("open", "high", "low", "close"))
    o, h, l, c = [x * scale for x in (raw_o, raw_h, raw_l, raw_c)]
    lc = np.log(c)
    lr = lc - lag(lc)
    r = np.expm1(lr)
    gap = np.log(o / lag(c))
    intra = np.log(c / o)
    a = get("amount")
    v = get("volume")
    turn = get("turnover_ratio")
    turn = np.where((turn >= 0) & (turn <= 1), turn, np.nan)
    shares = divide(v, np.where(turn > 0, turn, np.nan))
    cap = raw_c * shares
    market = get("market_return")
    market_level = get("market_log_index")
    regular = np.r_[False, np.diff(get("session_id")) == 1]
    paired_r = np.where(regular, r, np.nan)
    paired_m = np.where(regular, market, np.nan)
    mean = lambda x, n: w.stat(x, n, "mean")
    total = lambda x, n: w.stat(x, n, "sum")
    sd = lambda x, n, ddof=0: w.stat(x, n, "std", ddof)
    maximum = lambda x, n: w.stat(x, n, "max")
    minimum = lambda x, n: w.stat(x, n, "min")

    def emit(
        name,
        value,
        family,
        formula,
        lookback,
        fields="OHLC,QFQ",
        bounds=None,
        interpretation="",
    ):
        out[name] = np.asarray(value, float)
        meta.append(
            dict(
                name=name,
                family=family,
                formula=formula,
                lookback_observations=lookback,
                required_fields=fields.split(","),
                bounds=bounds,
                interpretation=interpretation,
                status="computed",
                availability="signal-close values, usable next exchange session",
                window_clock="valid trade observations; reset at QFQ break",
            )
        )

    mom = lambda n, skip=0: np.expm1(lag(lc, skip) - lag(lc, n + skip))
    for n in (10, 40, 126, 252):
        emit(
            f"log_momentum_{n}d",
            lc - lag(lc, n),
            "momentum",
            f"log(C_t/C_(t-{n}))",
            n + 1,
        )
    for n, skip in ((20, 5), (60, 5), (120, 20), (252, 20)):
        emit(
            f"skipped_momentum_{n}d_skip{skip}",
            mom(n, skip),
            "momentum",
            f"C_(t-{skip})/C_(t-{skip+n})-1",
            n + skip + 1,
        )
    for n in (20, 60, 120, 252):
        emit(
            f"risk_adjusted_momentum_{n}d",
            divide(total(lr, n), sd(lr, n, 1) * np.sqrt(n)),
            "momentum",
            f"sum_{n}(log(1+r))/(sample_std_{n}(log(1+r))*sqrt({n}))",
            n + 1,
        )
    for n in (20, 60, 120):
        emit(
            f"overnight_momentum_{n}d",
            np.expm1(total(gap, n)),
            "momentum",
            f"exp(sum_{n}(log(O_t/C_(t-1))))-1",
            n + 1,
        )
        emit(
            f"intraday_momentum_{n}d",
            np.expm1(total(intra, n)),
            "momentum",
            f"exp(sum_{n}(log(C/O)))-1",
            n,
        )
    for n in (20, 120):
        x = np.arange(n) - (n - 1) / 2
        slope = w.apply(lc, n, lambda z: (z @ x) / (x @ x))
        emit(
            f"price_trend_slope_{n}d",
            slope,
            "momentum",
            f"OLS slope of trailing {n} log(C) against observation index",
            n,
        )
        emit(
            f"price_trend_r2_{n}d",
            np.clip(divide(slope * slope * np.mean(x * x), sd(lc, n) ** 2), 0, 1),
            "momentum",
            f"OLS trend R^2, {n} observations",
            n,
            bounds=[0, 1],
        )
    for n in (20, 60):
        persistence = np.where(
            np.isfinite(r) & np.isfinite(lag(r)),
            (np.sign(r) == np.sign(lag(r))).astype(float),
            np.nan,
        )
        emit(
            f"sign_persistence_{n}d",
            mean(persistence, n),
            "momentum",
            f"mean_{n}(sign(r_t)==sign(r_(t-1)))",
            n + 2,
            bounds=[0, 1],
        )
    emit("reversal_fast_3d", -mom(3), "reversal", "-(C_t/C_(t-3)-1)", 4)
    for short, long in ((5, 20), (5, 60), (20, 120)):
        emit(
            f"reversal_short_long_{short}_{long}",
            divide(
                total(lr, short) / short - total(lag(lr, short), long) / long,
                sd(lr, long, 1),
            ),
            "reversal",
            f"(mean_last{short}(logret)-mean_previous{long}(logret))/std_{long}(logret)",
            short + long + 1,
        )
    for n in (5, 20, 60):
        emit(
            f"overnight_intraday_divergence_{n}d",
            mean(gap - intra, n),
            "reversal",
            f"mean_{n}(log(O/C_previous)-log(C/O))",
            n + 1,
        )
        emit(
            f"amount_weighted_reversal_{n}d",
            -divide(total(r * a, n), total(a, n)),
            "reversal",
            f"-sum_{n}(r*amount)/sum_{n}(amount)",
            n + 1,
            "OHLC,QFQ,amount",
        )
    for n in (20, 60):
        emit(
            f"standardized_reversal_{n}d",
            -divide(r, sd(r, n, 1)),
            "reversal",
            f"-r_t/sample_std_{n}(r)",
            n + 1,
        )
        emit(
            f"standardized_gap_reversal_{n}d",
            -divide(gap, sd(gap, n, 1)),
            "reversal",
            f"-log(O_t/C_previous)/sample_std_{n}(log(O/C_previous))",
            n + 1,
        )
    for n in (10, 40, 252):
        emit(
            f"annual_volatility_{n}d",
            sd(r, n, 1) * np.sqrt(252),
            "risk",
            f"sample_std_{n}(r)*sqrt(252)",
            n + 1,
            bounds=[0, None],
        )
    for n in (20, 60, 120):
        up = np.sqrt(mean(np.maximum(r, 0) ** 2, n))
        down = np.sqrt(mean(np.minimum(r, 0) ** 2, n))
        emit(
            f"upside_semivol_{n}d",
            up * np.sqrt(252),
            "risk",
            f"sqrt(252*mean_{n}(max(r,0)^2))",
            n + 1,
            bounds=[0, None],
        )
        emit(
            f"semivol_asymmetry_{n}d",
            divide(up - down, up + down),
            "risk",
            f"(upside_semivol_{n}-downside_semivol_{n})/(sum of the two)",
            n + 1,
            bounds=[-1, 1],
        )
    rs = np.log(h / o) * np.log(h / c) + np.log(l / o) * np.log(l / c)
    for n in (20, 60):
        emit(
            f"rogers_satchell_vol_{n}d",
            np.sqrt(np.maximum(mean(rs, n), 0) * 252),
            "risk",
            f"sqrt(252*mean_{n}(log(H/O)*log(H/C)+log(L/O)*log(L/C)))",
            n,
            bounds=[0, None],
        )
        k = 0.34 / (1.34 + (n + 1) / (n - 1))
        yz = sd(gap, n, 1) ** 2 + k * sd(intra, n, 1) ** 2 + (1 - k) * mean(rs, n)
        emit(
            f"yang_zhang_vol_{n}d",
            np.sqrt(np.maximum(yz, 0) * 252),
            "risk",
            f"sqrt(252*(var_sample(gap)+k*var_sample(intraday)+(1-k)*mean(RS))), n={n}, k={k:.12g}",
            n + 1,
            bounds=[0, None],
        )
        emit(
            f"return_var05_{n}d",
            w.apply(r, n, lambda z: np.quantile(z, 0.05, axis=1)),
            "risk",
            f"linear 5% quantile of {n} arithmetic returns",
            n + 1,
        )
        tail = int(np.ceil(0.05 * n))
        emit(
            f"return_es05_{n}d",
            w.apply(
                r,
                n,
                lambda z: np.mean(np.partition(z, tail - 1, axis=1)[:, :tail], axis=1),
            ),
            "risk",
            f"mean of worst {tail} returns in {n}-observation window",
            n + 1,
        )
        emit(
            f"overnight_variance_share_{n}d",
            divide(total(gap * gap, n), total(gap * gap + intra * intra, n)),
            "risk",
            f"sum_{n}(gap^2)/sum_{n}(gap^2+intraday^2)",
            n + 1,
            bounds=[0, 1],
        )
        rv = total(r * r, n)
        bv = np.pi / 2 * total(abs(r) * abs(lag(r)), n)
        emit(
            f"daily_jump_variation_proxy_{n}d",
            divide(np.maximum(rv - bv, 0), rv),
            "risk",
            f"max(sum(r^2)-pi/2*sum(abs(r_t*r_previous)),0)/sum(r^2), n={n}",
            n + 2,
            bounds=[0, 1],
            interpretation="Daily approximation; not intraday realized jump variation",
        )
    for n in (20, 60, 120):
        dd = w.apply(lc, n, lambda z: np.expm1(z - np.maximum.accumulate(z, axis=1)))
        # dd is a matrix, retained only for this short window.
        emit(
            f"ulcer_index_{n}d",
            np.sqrt(np.mean(dd * dd, axis=1)),
            "risk",
            f"sqrt(mean_{n}((C/within-window-running-peak-1)^2))",
            n,
            bounds=[0, 1],
        )
        duration = np.where(
            np.isfinite(dd).all(axis=1), np.mean(dd < 0, axis=1), np.nan
        )
        emit(
            f"drawdown_time_share_{n}d",
            duration,
            "risk",
            f"fraction below within-window historical peak, n={n}",
            n,
            bounds=[0, 1],
        )
    emit(
        "volatility_of_volatility_20_60d",
        sd(sd(r, 20, 1), 60, 1),
        "risk",
        "sample_std_60(sample_std_20(r))",
        80,
        bounds=[0, None],
    )
    delta = c - lag(c)
    up = np.maximum(delta, 0)
    down = np.maximum(-delta, 0)
    for n in (6, 28):
        emit(
            f"rsi_wilder_{n}d",
            100 * divide(ema(up, n, 1 / n), ema(up, n, 1 / n) + ema(down, n, 1 / n)),
            "technical",
            f"100*WilderMean_{n}(positive price change)/WilderMean_{n}(absolute price change)",
            n + 1,
            bounds=[0, 100],
        )
    k14 = 100 * divide(c - minimum(l, 14), maximum(h, 14) - minimum(l, 14))
    d14 = mean(k14, 3)
    emit(
        "stochastic_k_14d",
        k14,
        "technical",
        "100*(C-min14(L))/(max14(H)-min14(L))",
        14,
        bounds=[0, 100],
    )
    emit(
        "stochastic_d_14_3d",
        d14,
        "technical",
        "SMA3(stochastic K14)",
        16,
        bounds=[0, 100],
    )
    emit(
        "stochastic_j_14_3d",
        3 * k14 - 2 * d14,
        "technical",
        "3*K14-2*D14, deliberately not clipped",
        16,
    )
    tp = (h + l + c) / 3
    raw_tp = (raw_h + raw_l + raw_c) / 3
    money = raw_tp * v
    tp_delta = tp - lag(tp)
    for n in (14, 28):
        deviation = w.apply(
            tp, n, lambda z: np.mean(abs(z - z.mean(axis=1)[:, None]), axis=1)
        )
        emit(
            f"cci_{n}d",
            divide(tp - mean(tp, n), 0.015 * deviation),
            "technical",
            f"(TP-mean_{n}(TP))/(0.015*mean(abs(TP_window-current_window_mean)))",
            n,
        )
        positive = np.where(
            np.isfinite(tp_delta), np.where(tp_delta > 0, money, 0), np.nan
        )
        negative = np.where(
            np.isfinite(tp_delta), np.where(tp_delta < 0, money, 0), np.nan
        )
        emit(
            f"mfi_{n}d",
            100 * divide(total(positive, n), total(positive + negative, n)),
            "technical",
            f"100*sum_{n}(rawTP*rawV on adjusted TP up days)/sum_{n}(rawTP*rawV on adjusted TP changed days)",
            n + 1,
            "OHLC,QFQ,volume",
            bounds=[0, 100],
            interpretation="Adjusted-price direction, raw-notional weights; no inferred active buyer flow",
        )
    for n in (20, 60):
        emit(
            f"bollinger_width_{n}d",
            4 * divide(sd(c, n, 1), mean(c, n)),
            "technical",
            f"4*sample_std_{n}(C)/mean_{n}(C)",
            n,
            bounds=[0, None],
        )
    for n in (10, 40, 120):
        emit(
            f"ema_gap_{n}d",
            divide(c, ema(c, n)) - 1,
            "technical",
            f"C/EMA_{n}(C)-1; arithmetic seed, alpha=2/(n+1)",
            n,
        )
    tr = np.maximum(h - l, np.maximum(abs(h - lag(c)), abs(l - lag(c))))
    tr[0] = np.nan
    dh = h - lag(h)
    dl = lag(l) - l
    plus = np.where(np.isfinite(dh), np.where((dh > dl) & (dh > 0), dh, 0), np.nan)
    minus = np.where(np.isfinite(dl), np.where((dl > dh) & (dl > 0), dl, 0), np.nan)
    plusdi = 100 * divide(ema(plus, 14, 1 / 14), ema(tr, 14, 1 / 14))
    minusdi = 100 * divide(ema(minus, 14, 1 / 14), ema(tr, 14, 1 / 14))
    for name, value, formula, lookback in [
        ("dmi_plus_14d", plusdi, "100*Wilder14(positive DM)/Wilder14(TR)", 15),
        ("dmi_minus_14d", minusdi, "100*Wilder14(negative DM)/Wilder14(TR)", 15),
        (
            "adx_wilder_14d",
            ema(100 * divide(abs(plusdi - minusdi), plusdi + minusdi), 14, 1 / 14),
            "Wilder14(100*abs(DIplus-DIminus)/(DIplus+DIminus))",
            28,
        ),
    ]:
        emit(name, value, "technical", formula, lookback, bounds=[0, 100])
    emit(
        "atr_pct_28d",
        divide(ema(tr, 28, 1 / 28), c),
        "technical",
        "Wilder28(TR)/C",
        29,
        bounds=[0, None],
    )
    for n in (20, 60):
        aroon = w.apply(
            h, n, lambda z: n - 1 - np.argmax(z[:, ::-1], axis=1)
        ) - w.apply(l, n, lambda z: n - 1 - np.argmin(z[:, ::-1], axis=1))
        aroon = np.where(
            np.isfinite(w.view(c, n)).all(axis=1), 100 * aroon / (n - 1), np.nan
        )
        emit(
            f"aroon_oscillator_{n}d",
            aroon,
            "technical",
            f"100*(index_most_recent_high-index_most_recent_low)/({n}-1)",
            n,
            bounds=[-100, 100],
        )
    emit(
        "tsi_13_25",
        100 * divide(ema(ema(delta, 25), 13), ema(ema(abs(delta), 25), 13)),
        "technical",
        "100*EMA13(EMA25(deltaC))/EMA13(EMA25(abs(deltaC)))",
        38,
        bounds=[-100, 100],
    )
    chop = 100 * divide(
        np.log10(divide(total(tr, 14), maximum(h, 14) - minimum(l, 14))), np.log10(14)
    )
    emit(
        "choppiness_14d",
        chop,
        "technical",
        "100*log10(sum14(TR)/(max14(H)-min14(L)))/log10(14)",
        15,
        interpretation="Can exceed conventional 0..100 near large gaps; not clipped",
    )
    for n in (5, 60, 120):
        emit(
            f"turnover_average_{n}d",
            mean(turn, n),
            "liquidity",
            f"mean_{n}(turnover_ratio)",
            n,
            "turnover_ratio",
            bounds=[0, 1],
        )
    for n in (20, 60):
        emit(
            f"amount_median_{n}d",
            w.stat(a, n, "median"),
            "liquidity",
            f"median_{n}(amount)",
            n,
            "amount",
            bounds=[0, None],
        )
        emit(
            f"amount_cv_{n}d",
            divide(sd(a, n, 1), mean(a, n)),
            "liquidity",
            f"sample_std_{n}(amount)/mean_{n}(amount)",
            n,
            "amount",
            bounds=[0, None],
        )
        emit(
            f"turnover_cv_{n}d",
            divide(sd(turn, n, 1), mean(turn, n)),
            "liquidity",
            f"sample_std_{n}(turnover)/mean_{n}(turnover)",
            n,
            "turnover_ratio",
            bounds=[0, None],
        )
        emit(
            f"return_turnover_corr_{n}d",
            w.corr(r, turn, n),
            "liquidity",
            f"corr_{n}(r,turnover_ratio)",
            n + 1,
            "OHLC,QFQ,turnover_ratio",
            bounds=[-1, 1],
        )
        emit(
            f"amivest_proxy_{n}d",
            divide(total(a, n), total(abs(r), n)),
            "liquidity",
            f"sum_{n}(amount)/sum_{n}(abs(r))",
            n + 1,
            "OHLC,QFQ,amount",
            bounds=[0, None],
        )
        cov = w.cov(delta, lag(delta), n)
        emit(
            f"roll_spread_proxy_{n}d",
            2 * divide(np.sqrt(np.maximum(-cov, 0)), c),
            "liquidity",
            f"2*sqrt(max(-cov_{n}(deltaC_t,deltaC_previous),0))/C_t",
            n + 2,
            bounds=[0, None],
            interpretation="Daily Roll estimator proxy, not observed bid/ask spread",
        )
        downamount = np.where(np.isfinite(r), np.where(r < 0, a, 0), np.nan)
        emit(
            f"down_day_amount_share_{n}d",
            divide(total(downamount, n), total(a, n)),
            "liquidity",
            f"sum_{n}(amount on negative-return days)/sum_{n}(amount)",
            n + 1,
            "OHLC,QFQ,amount",
            bounds=[0, 1],
        )
        emit(
            f"amount_concentration_{n}d",
            divide(total(a * a, n), total(a, n) ** 2),
            "liquidity",
            f"sum_{n}(amount^2)/sum_{n}(amount)^2",
            n,
            "amount",
            bounds=[0, 1],
        )

        def entropy(z):
            p = divide(z, z.sum(axis=1)[:, None])
            return -np.sum(
                np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0), axis=1
            ) / np.log(n)

        ent = w.apply(a, n, entropy)
        ent[~np.isfinite(w.view(a, n)).all(axis=1)] = np.nan
        emit(
            f"amount_entropy_{n}d",
            ent,
            "liquidity",
            f"-sum(p_i*log(p_i))/log({n}), p_i=amount_i/window_sum",
            n,
            "amount",
            bounds=[0, 1],
        )
        emit(
            f"signed_amihud_{n}d",
            1e8 * mean(divide(r, a), n),
            "liquidity",
            f"1e8*mean_{n}(r/amount)",
            n + 1,
            "OHLC,QFQ,amount",
        )
    emit(
        "liquidity_trend_5_60d",
        divide(mean(a, 5), mean(a, 60)) - 1,
        "liquidity",
        "mean5(amount)/mean60(amount)-1",
        60,
        "amount",
    )
    vwapgap = divide(raw_c, divide(a, v)) - 1
    emit(
        "daily_close_vwap_gap",
        vwapgap,
        "liquidity",
        "raw_close/(raw_amount/raw_volume)-1",
        1,
        "close,amount,volume",
    )
    for n in (20, 60):
        emit(
            f"daily_close_vwap_gap_mean_{n}d",
            mean(vwapgap, n),
            "liquidity",
            f"mean_{n}(raw_close/(amount/volume)-1)",
            n,
            "close,amount,volume",
        )
    for field, stem in [
        ("pe_ttm", "earnings"),
        ("pb_mrq", "book"),
        ("ps_ttm", "sales"),
        ("pcf_ncf_ttm", "netcash"),
    ]:
        den = get(field)
        den = np.where(den > 0, den, np.nan) if field in ("pb_mrq", "ps_ttm") else den
        value = divide(1, den)
        win = w.view(value, 252)
        cur = win[:, -1][:, None]
        valid = np.isfinite(win).all(axis=1)
        percentile = (
            (win < cur).sum(axis=1) + 0.5 * ((win == cur).sum(axis=1) - 1)
        ) / 251
        percentile[~valid] = np.nan
        emit(
            f"{stem}_yield_history_rank_252d",
            percentile,
            "value",
            f"(count(prior 251 yields < current)+0.5*count(prior ties))/251, yield=1/{field}",
            252,
            field,
            bounds=[0, 1],
        )
        emit(
            f"{stem}_yield_history_z_252d",
            divide(value - mean(value, 252), sd(value, 252)),
            "value",
            f"(1/{field}-mean252(1/{field}))/population_std252(1/{field})",
            252,
            field,
        )
        emit(
            f"{stem}_yield_change_63d",
            value - lag(value, 63),
            "value",
            f"1/{field}_t-1/{field}_(t-63)",
            64,
            field,
        )
    pe, pb, ps, pcf = [get(k) for k in ("pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm")]
    pb = np.where(pb > 0, pb, np.nan)
    ps = np.where(ps > 0, ps, np.nan)
    proxies = {
        "roe": divide(pb, pe),
        "net_margin": divide(ps, pe),
        "netcash_margin": divide(ps, pcf),
        "netcash_earnings": divide(np.where(pe > 0, pe, np.nan), pcf),
    }
    for name, value in proxies.items():
        fields = "pe_ttm,pb_mrq,ps_ttm,pcf_ncf_ttm"
        expression = {
            "roe": "PB/PE",
            "net_margin": "PS/PE",
            "netcash_margin": "PS/PCF",
            "netcash_earnings": "positive_PE/PCF",
        }[name]
        emit(
            f"{name}_proxy_change_63d",
            value - lag(value, 63),
            "quality_proxy",
            f"({expression})_t-({expression})_(t-63)",
            64,
            fields,
            interpretation="Valuation-implied proxy change; not financial-report YoY growth",
        )
        emit(
            f"{name}_proxy_stability_252d",
            -sd(value, 252, 1),
            "quality_proxy",
            f"-sample_std252({expression})",
            252,
            fields,
        )
        x = np.arange(126) - 62.5
        trend = w.apply(value, 126, lambda z: (z @ x) / (x @ x))
        emit(
            f"{name}_proxy_trend_126d",
            126 * trend,
            "quality_proxy",
            f"126*OLS slope126({expression})",
            126,
            fields,
        )
    for n in (63, 252):
        emit(
            f"float_share_change_proxy_{n}d",
            divide(shares, lag(shares, n)) - 1,
            "size",
            f"(volume/turnover)_t/(volume/turnover)_(t-{n})-1",
            n + 1,
            "volume,turnover_ratio",
            interpretation="Includes share splits and float changes; not a pure issuance measure",
        )
    for n in (20, 60):
        emit(
            f"amount_to_float_cap_{n}d",
            divide(mean(a, n), cap),
            "size",
            f"mean_{n}(amount)/(raw_close*volume/turnover)",
            n,
            "amount,close,volume,turnover_ratio",
            bounds=[0, None],
        )
    for n in (20, 120):
        covariance = w.cov(paired_r, paired_m, n)
        varm = sd(paired_m, n) ** 2
        beta = divide(covariance, np.where(varm > 1e-14, varm, np.nan))
        emit(
            f"calendar_aligned_beta_{n}d",
            beta,
            "market_relation",
            f"cov_{n}(stock return,CSI300 return)/var_{n}(CSI300 return); each stock link must be one session",
            n + 1,
            "OHLC,QFQ,session_id,CSI300",
        )
        residual = np.maximum(sd(paired_r, n) ** 2 - beta * covariance, 0)
        emit(
            f"annual_idiosyncratic_vol_{n}d",
            np.sqrt(252 * residual),
            "market_relation",
            f"sqrt(252*(var_{n}(r)-beta_{n}*cov_{n}(r,m)))",
            n + 1,
            "OHLC,QFQ,session_id,CSI300",
            bounds=[0, None],
        )
    for n in (60, 120):
        for sign, label in [(-1, "down"), (1, "up")]:
            # Conditional beta uses at least 10 paired observations but a full n-row horizon.
            x = pd.Series(np.where(paired_m * sign > 0, paired_m, np.nan))
            y = pd.Series(np.where(paired_m * sign > 0, paired_r, np.nan))
            valid = np.isfinite(x) & np.isfinite(y)
            x = x.where(valid)
            y = y.where(valid)
            beta = divide(
                x.rolling(n, min_periods=10).cov(y, ddof=0).to_numpy(),
                x.rolling(n, min_periods=10).var(ddof=0).to_numpy(),
            )
            if reference:
                xx = w.view(x, n)
                yy = w.view(y, n)
                ok = np.isfinite(xx) & np.isfinite(yy)
                count = ok.sum(axis=1)
                xm = divide(np.nansum(xx, axis=1), count)
                ym = divide(np.nansum(yy, axis=1), count)
                beta = divide(
                    np.nansum((xx - xm[:, None]) * (yy - ym[:, None]), axis=1),
                    np.nansum((xx - xm[:, None]) ** 2, axis=1),
                )
                beta[count < 10] = np.nan
            beta[: n - 1] = np.nan
            emit(
                f"{label}_market_beta_{n}d",
                beta,
                "market_relation",
                f"conditional beta on market {label} days within {n} observations, min 10 pairs; gaps excluded",
                n + 1,
                "OHLC,QFQ,session_id,CSI300",
            )
        emit(
            f"market_correlation_{n}d",
            w.corr(paired_r, paired_m, n),
            "market_relation",
            f"corr_{n}(stock r,CSI300 r), consecutive-session pairs",
            n + 1,
            "OHLC,QFQ,session_id,CSI300",
            bounds=[-1, 1],
        )
        # Direct window-centred coskewness; a full paired window is required.
        xx = w.view(paired_r, n)
        yy = w.view(paired_m, n)
        xx = xx - xx.mean(axis=1)[:, None]
        yy = yy - yy.mean(axis=1)[:, None]
        coskew = divide(
            np.mean(xx * yy * yy, axis=1),
            np.sqrt(np.mean(xx * xx, axis=1)) * np.mean(yy * yy, axis=1),
        )
        emit(
            f"market_coskewness_{n}d",
            coskew,
            "market_relation",
            f"mean_{n}((r-mean(r))*(m-mean(m))^2)/(std0(r)*var0(m))",
            n + 1,
            "OHLC,QFQ,session_id,CSI300",
        )
        emit(
            f"market_relative_momentum_{n}d",
            mom(n) - np.expm1(market_level - lag(market_level, n)),
            "market_relation",
            f"stock return across {n} trade observations minus CSI300 return across exactly the same calendar endpoints",
            n + 1,
            "OHLC,QFQ,session_id,CSI300",
        )
    emit(
        "lagged_market_correlation_60d",
        w.corr(paired_r, lag(paired_m), 60),
        "market_relation",
        "corr60(stock r_t,CSI300 r_previous_stock_observation), each paired stock link consecutive",
        62,
        "OHLC,QFQ,session_id,CSI300",
        bounds=[-1, 1],
    )
    for n in (20, 60):
        gapspan = divide(get("session_id") - lag(get("session_id"), n - 1), n - 1) - 1
        emit(
            f"observation_gap_fraction_{n}d",
            gapspan,
            "trading_activity",
            f"(session_id_t-session_id_(t-{n-1}))/({n}-1)-1",
            n,
            "session_id",
            bounds=[0, None],
        )
        emit(
            f"one_price_bar_share_{n}d",
            mean((raw_h == raw_l).astype(float), n),
            "trading_activity",
            f"mean_{n}(raw_high==raw_low); not a legal limit-up detector",
            n,
            "high,low",
            bounds=[0, 1],
        )
    result = pd.DataFrame(out)
    result.attrs["catalog"] = meta
    return result


PENDING_FINANCIALS = {
    "profitability": {
        "roe_statement": "TTM net profit / average equity",
        "roa_statement": "TTM net profit / average assets",
        "roic_statement": "NOPAT / average invested capital",
        "gross_margin_statement": "TTM gross profit / TTM revenue",
        "operating_margin_statement": "TTM operating profit / TTM revenue",
    },
    "cash_quality": {
        "cfo_to_profit_statement": "TTM CFO / TTM net profit",
        "accrual_to_assets_statement": "(TTM net profit-TTM CFO)/average assets",
        "fcf_to_assets_statement": "(TTM CFO-TTM capex)/average assets",
        "cfo_to_revenue_statement": "TTM CFO / TTM revenue",
        "cash_to_debt_statement": "cash / interest-bearing debt",
    },
    "financial_health": {
        "debt_to_assets_statement": "total liabilities / total assets",
        "current_ratio_statement": "current assets / current liabilities",
        "quick_ratio_statement": "(current assets-inventory)/current liabilities",
        "interest_coverage_statement": "TTM EBIT / TTM interest expense",
        "equity_multiplier_statement": "assets / equity",
    },
    "growth_statement": {
        "revenue_growth_yoy_statement": "TTM revenue / same-period TTM revenue one year earlier-1",
        "profit_growth_yoy_statement": "(TTM net profit-prior-year TTM net profit)/abs(prior-year TTM net profit)",
        "cfo_growth_yoy_statement": "(TTM CFO-prior-year TTM CFO)/abs(prior-year TTM CFO)",
        "asset_growth_yoy_statement": "assets / prior-year same-quarter assets-1",
        "roe_change_yoy_statement": "current statement ROE-prior-year same-quarter ROE",
    },
    "efficiency_statement": {
        "asset_turnover_statement": "TTM revenue / average assets",
        "receivable_turnover_statement": "TTM revenue / average receivables",
        "inventory_turnover_statement": "TTM cost of goods sold / average inventory",
        "cash_conversion_cycle_statement": "receivable days+inventory days-payable days",
    },
    "enterprise_value": {
        "ebit_to_ev_statement": "TTM EBIT / (total market cap+net debt)",
        "ebitda_to_ev_statement": "TTM EBITDA / (total market cap+net debt)",
        "fcf_yield_statement": "TTM free cash flow / total market cap",
    },
}


def pending_catalog():
    return [
        dict(
            name=name,
            family=family,
            formula=formula,
            status="awaiting_statement_source",
            required_fields=[
                "announcement_date",
                "report_period",
                "revision",
                "statement_line_items",
            ],
            availability="next exchange session after actual announcement of each vintage; latest eligible report period",
            interpretation="Not materialized, not zero-filled, not counted as a usable factor",
        )
        for family, items in PENDING_FINANCIALS.items()
        for name, formula in items.items()
    ]
