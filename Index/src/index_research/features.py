"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc

NAMES = [
    "minus_log_C_C5",
    "log_C_C20",
    "log_C_C60",
    "log_C20_C120",
    "log_C_C252",
    "std_return20",
    "std_return60",
    "std_return120",
    "downside_rms60",
    "mean_range_over_close20",
    "signed_path_efficiency60",
    "mean_log_close_open5",
    "mean_log_open_previous_mark20",
    "log_ADV20_CNY",
    "log_ADV20_ADV60",
    "mean_Amihud20",
    "close_over_max252_minus_one",
    "vol20_over_120",
]

COLS = [f"x{i:02d}" for i in range(1, 19)]

FIELDS = [
    "security_id",
    "trade_date",
    "available_date",
    "adjusted_mark_close",
    "adjusted_open",
    "adjusted_high",
    "adjusted_low",
    "adjusted_close",
    "amount",
    "reference_proxy_return",
    "adjustment_segment",
    "adjustment_linked",
    "is_st",
    "observed_trade",
    "execution_eligible",
    "price_treatment",
]


def clock(dates):
    dates = pd.DatetimeIndex(dates)
    anchors = dates[~dates.to_period("W-SUN").duplicated()]
    pred = set(anchors[anchors.year >= 2020]) | {
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2024-08-07"),
    }
    return set(anchors), pred


def calculate(t, idx, ids, decision, anchors, pred):
    # Dense matrices exist only for this date window and security batch.
    d = idx.get_indexer(pd.DatetimeIndex(t["trade_date"].to_numpy()))
    s = ids.get_indexer(t["security_id"].to_pylist())
    assert (d >= 0).all() and (s >= 0).all()
    dimensions = (len(idx), len(ids))
    offsets = d * len(ids) + s
    assert np.unique(offsets).size == len(offsets)

    def grid(values):
        z = np.full(dimensions, np.nan)
        z[d, s] = values
        return pd.DataFrame(z)

    def field(key):
        return grid(t[key].to_numpy(zero_copy_only=False))

    original = field("adjusted_mark_close")
    present = grid(np.ones(len(t))).notna()
    available = pd.DatetimeIndex(t["available_date"].to_numpy())
    timely = grid(
        (d + 1 < len(idx)) & (available <= idx[np.minimum(d + 1, len(idx) - 1)])
    ).eq(1)
    disputed = grid(
        pc.starts_with(t["price_treatment"], "disputed").to_numpy(zero_copy_only=False)
    ).eq(1)
    seg = field("adjustment_segment")
    mark = original.where(timely & ~disputed & original.gt(0))
    ret = field("reference_proxy_return").where(timely & ~disputed)
    linked = (
        field("adjustment_linked").eq(1)
        & seg.eq(seg.shift())
        & ret.gt(-1)
        & np.isfinite(ret)
    )
    st = field("is_st")
    history = mark.rolling(253).count().eq(253) & linked.rolling(252).sum().eq(252)
    good = timely & ~disputed & st.eq(0) & history
    real = (
        field("observed_trade").eq(1)
        & field("execution_eligible").eq(1)
        & timely
        & ~disputed
    )
    o = field("adjusted_open").where(real)
    o = o.where(o > 0)
    c = field("adjusted_close").where(real)
    hi = field("adjusted_high").where(real)
    lo = field("adjusted_low").where(real)
    amount = field("amount").where(timely & ~disputed)
    amount = amount.where(amount.ge(0))
    ret = ret.where(linked)
    logr = np.log1p(ret)
    lm = np.log(mark)
    v20 = ret.rolling(20).std()
    v120 = ret.rolling(120).std()
    adv20 = amount.rolling(20).mean()
    adv60 = amount.rolling(60).mean()
    safe_log = lambda x: np.log(x.where(x > 0))

    def sample(x, positions):
        return x.to_numpy()[positions].flatten()

    entry = idx.get_indexer(decision)
    f = entry - 1
    assert (f >= 0).all()
    raw = [
        -(lm - lm.shift(5)),
        lm - lm.shift(20),
        lm - lm.shift(60),
        lm.shift(20) - lm.shift(120),
        lm - lm.shift(252),
        v20,
        ret.rolling(60).std(),
        v120,
        np.sqrt(ret.clip(upper=0).pow(2).rolling(60).mean()),
        ((hi - lo) / c).rolling(20).mean(),
        logr.rolling(60).sum() / logr.abs().rolling(60).sum(),
        safe_log(c / o).rolling(5).mean(),
        safe_log(o / mark.shift()).rolling(20).mean(),
        safe_log(adv20),
        safe_log(adv20 / adv60),
        (ret.abs() / amount.where(amount.gt(0))).rolling(20).mean(),
        mark / mark.rolling(252).max() - 1,
        v20 / v120,
    ]
    day = np.repeat(decision.strftime("%Y-%m-%d"), len(ids))
    result = pd.DataFrame(
        {
            "trade_date": day,
            "feature_date": np.repeat(idx[f].strftime("%Y-%m-%d"), len(ids)),
            "security_id": np.tile(ids, len(entry)),
            "is_train_anchor": np.repeat(decision.isin(anchors), len(ids)),
            "is_prediction_decision": np.repeat(decision.isin(pred), len(ids)),
            "x_eligible": sample(good, f),
        }
    )
    result["x_reason"] = np.select(
        [
            ~sample(timely, f),
            sample(disputed, f),
            np.isnan(sample(st, f)),
            sample(st, f) != 0,
            ~sample(history, f),
        ],
        [
            "delayed_quote",
            "disputed_quote",
            "unknown_ST",
            "ST",
            "insufficient_comparable_history",
        ],
        default="eligible",
    )
    for name, val in zip(COLS, raw):
        result[name] = sample(val, f)
    # Endpoints are independent from signal eligibility. No forward fields enter rank or eligibility.
    exitidx = entry + 5
    known = entry + 6
    bounded = known < len(idx)
    clipped = np.minimum(exitidx, len(idx) - 1)
    entry_open = sample(o, entry)
    exit_open = sample(o, clipped)
    se = sample(seg, entry)
    sx = sample(seg, clipped)
    result["entry_observed"] = sample(real, entry) & np.isfinite(entry_open)
    result["exit_observed"] = (
        np.repeat(exitidx < len(idx), len(ids))
        & sample(real, clipped)
        & np.isfinite(exit_open)
    )
    result["label_exit"] = np.repeat(
        [idx[i].date().isoformat() if i < len(idx) else None for i in exitidx], len(ids)
    )
    result["label_known"] = np.repeat(
        [idx[i].date().isoformat() if i < len(idx) else None for i in known], len(ids)
    )
    result["label_reason"] = np.select(
        [
            ~np.repeat(bounded, len(ids)),
            ~result.entry_observed,
            ~result.exit_observed,
            ~np.isfinite(se) | (sx != se),
        ],
        ["right_censored", "entry_unavailable", "exit_unavailable", "segment_break"],
        default="complete",
    )
    result["open5d"] = np.where(
        result.label_reason.eq("complete"), exit_open / entry_open - 1, np.nan
    )
    result.loc[result.open5d.isna(), "label_known"] = None
    return result.loc[sample(present, f)].reset_index(drop=True)


def rank_and_label(frame):
    g = frame.x_eligible
    valid = frame.loc[g, COLS].replace([np.inf, -np.inf], np.nan)
    flags = valid.notna()
    frame["feature_valid_mask"] = np.uint32(0)
    frame.loc[g, "feature_valid_mask"] = flags.to_numpy(np.uint32) @ (
        1 << np.arange(18, dtype=np.uint32)
    )
    groups = valid.groupby(frame.loc[g, "trade_date"])
    rank = 2 * (groups.rank(method="average") - 1) / (groups.transform("count") - 1) - 1
    frame[COLS] = np.nan
    frame.loc[g, COLS] = rank.fillna(0)
    y = frame.x_eligible & frame.is_train_anchor & frame.open5d.notna()
    Y = frame.loc[y, "open5d"]
    dates = frame.loc[y, "trade_date"]
    quant = Y.groupby(dates).quantile([0.01, 0.99]).unstack()
    clipped = Y.clip(dates.map(quant[0.01]), dates.map(quant[0.99]))
    frame["target"] = np.nan
    frame.loc[y, "target"] = clipped - clipped.groupby(dates).transform("mean")
    return frame, flags.sum().astype(int).to_dict()
