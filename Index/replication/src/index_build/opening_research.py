"""Five-session targets and controlled score fits for opening execution."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


LABELS = ("close5d", "open5d")


def five_session_labels(quotes, calendar):
    """Derive labels from raw OHLC and audited reference prices on an exchange calendar.

    Input is the canonical action-audited daily table. A missing observation,
    suspension, or unverified link inside the holding path leaves both targets missing.
    The entry day needs a usable quote and can start a new price segment.
    """
    sessions = pd.DatetimeIndex(calendar)
    keys = ["security_id", "trade_date"]
    q = quotes[[*keys, "open", "close", "pre_close", "observed_trade", "qfq_status"]].copy()
    q["trade_date"] = pd.to_datetime(q.trade_date)
    if (sessions.hasnans or sessions.has_duplicates or not sessions.is_monotonic_increasing
            or q[keys].isna().any(axis=None) or q.duplicated(keys).any()):
        raise ValueError("Expected canonical security-days and a unique increasing exchange calendar")
    session = sessions.get_indexer(q.trade_date)
    if (session < 0).any():
        raise ValueError("A quote is outside the exchange calendar")
    q = q.assign(session=session).sort_values(["security_id", "session"], ignore_index=True)
    observed = q.observed_trade.eq(True)
    price = q[["open", "close"]]
    opens_and_closes = np.isfinite(price).all(axis=1) & price.gt(0).all(axis=1) & observed
    usable_endpoint = opens_and_closes & q.qfq_status.isin(["linked", "segment_start"])
    ref_valid = np.isfinite(q.pre_close) & q.pre_close.gt(0)
    gross = (q.close / q.pre_close).where(opens_and_closes & ref_valid & q.qfq_status.eq("linked"))
    q["gross"] = gross
    q["intraday"] = (q.close / q.open).where(usable_endpoint)
    q["close_to_open"] = (q.open / q.pre_close).where(gross.notna())
    daily = q.groupby("security_id", sort=False)
    entry = daily.intraday.shift(-1)
    continuous = daily.session.shift(-6).eq(q.session + 6) & daily.session.shift(-1).eq(q.session + 1)
    through_day_five = daily.gross.shift(-2)
    for offset in (3, 4, 5):
        through_day_five *= daily.gross.shift(-offset)
    close_label = through_day_five * daily.gross.shift(-6) - 1
    open_label = entry * through_day_five * daily.close_to_open.shift(-6) - 1
    # Both labels use a common sample and the same conservative maturity date.
    maturity = pd.Series(sessions, index=np.arange(len(sessions))).reindex(q.session + 7).to_numpy()
    valid = continuous & entry.notna() & close_label.notna() & open_label.notna() & pd.notna(maturity)
    return q[keys].assign(close5d=close_label.where(valid), open5d=open_label.where(valid),
                          label_known_date=maturity)


def paired_scores(features, targets, columns, decision_date, *, first_train,
                  x_method="rank", y_method="center", model="ridge", penalty=.01, depth=3):
    """Fit both target arms on the same mature rows; score all admitted names.

    Features contain the full eligible, point-in-time universe for each date,
    one row per security with an independently verified first available date.
    Caller supplies an outer fit window and fixes the configuration before
    inspecting that window's scores or returns.
    """
    keys = ["security_id", "trade_date"]
    cutoff = pd.Timestamp(decision_date)
    frame = features.loc[:, [*keys, "available_date", *columns]].copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    available = pd.to_datetime(frame.available_date)
    frame = frame.loc[frame.trade_date.between(pd.Timestamp(first_train), cutoff)
                      & available.eq(frame.trade_date)].copy()
    if not columns or frame.duplicated(keys).any() or frame[keys].isna().any(axis=None):
        raise ValueError("Expected unique point-in-time rows with a declared feature set")
    # Keep cross-section size independent of future label existence.
    x = frame[columns].replace([np.inf, -np.inf], np.nan)
    by_day = x.groupby(frame.trade_date, sort=False)
    x = x.fillna(by_day.transform("median")).fillna(0)
    by_day = x.groupby(frame.trade_date, sort=False)
    if x_method == "rank":
        count = by_day.transform("size").sub(1).replace(0, np.nan)
        x = by_day.rank(method="average").sub(1).div(count, axis=0).mul(2).sub(1).fillna(0)
    elif x_method == "z":
        x = ((x - by_day.transform("mean")) / by_day.transform("std").replace(0, np.nan)).clip(-3, 3).fillna(0)
    else:
        raise ValueError("Unknown X transform")
    joined = frame[keys].join(x).merge(targets, on=keys, how="left", validate="one_to_one")
    mature = (joined.trade_date.lt(cutoff) & joined.label_known_date.lt(cutoff)
              & np.isfinite(joined[list(LABELS)]).all(axis=1))
    score = joined.loc[joined.trade_date.eq(cutoff), keys].copy()
    if not mature.any() or score.empty or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Both mature training rows and a decision cross-section are required")
    train = joined.loc[mature]
    y = train[list(LABELS)]
    group = y.groupby(train.trade_date, sort=False)
    if y_method == "center":
        y = y - group.transform("median")
    elif y_method == "z":
        y = ((y - group.transform("mean")) / group.transform("std").replace(0, np.nan)).clip(-3, 3).fillna(0)
    elif y_method == "rank":
        size = group.transform("size").sub(1).replace(0, np.nan)
        y = group.rank().sub(1).div(size, axis=0).mul(2).sub(1).fillna(0)
    elif y_method != "raw":
        raise ValueError("Unknown Y transform")
    # One unit of total loss weight per session, regardless of names covered.
    days = train.trade_date
    sample_weight = 1 / days.groupby(days, sort=False).transform("size")
    current = joined.loc[joined.trade_date.eq(cutoff), columns]
    if model == "ridge":
        estimator = Ridge(alpha=penalty * sample_weight.sum())
        estimator.fit(train[columns], y, sample_weight=sample_weight)
        score[list(LABELS)] = estimator.predict(current)
    elif model == "hist_gbdt":
        # Rescale weights to mean one to keep tree regularization comparable across cross-sections.
        tree_weight = sample_weight / sample_weight.mean()
        for label in LABELS:
            estimator = HistGradientBoostingRegressor(max_iter=240, max_depth=depth,
                min_samples_leaf=256, learning_rate=.04, l2_regularization=penalty,
                early_stopping=False, random_state=0)
            estimator.fit(train[columns], y[label], sample_weight=tree_weight)
            score[label] = estimator.predict(current)
    else:
        raise ValueError("Unknown paired score model")
    return score, {"train_rows": len(train), "train_days": days.nunique(),
                   "last_training_label_known_date": train.label_known_date.max()}
