"""Check daily price/volume inputs against minute and corporate-action witnesses."""

import json

import numpy as np
import pandas as pd

from audit_research_data import BEGIN, END, LAST, MINUTES, OUTPUT, QFQ, ROOT, load_json, relative, save_json


KEY = ["instrument_id", "trade_date"]
OHLC = ["open", "high", "low", "close"]
FIELDS = [*KEY, *OHLC, "source", "observed_trade", "canonical_security_day", "pre_close", "volume", "amount",
          "turn", "turnover_ratio", "vwap_est", "pct_chg", "session_id", "qfq_history_multiplier", "qfq_status"]


def verify_ohlc_anomaly(observed):
    manifest = load_json(MINUTES / "manifest.json")
    day = pd.Timestamp(observed.trade_date)
    use = [("trade_date", "=", day), ("instrument_id", "=", observed.instrument_id)]
    ref = pd.read_parquet(MINUTES / manifest["security_days"], columns=["bar_partition"], filters=use)
    if len(ref) != 1:
        raise ValueError("Missing verified minute witness")
    meta = manifest["bar_partitions"][str(ref.bar_partition.iloc[0])]
    bars = pd.read_parquet(MINUTES / meta["path"], filters=use).sort_values("timestamp")
    price = bars.loc[bars.shares.gt(0) & bars.quote_valid & bars.trades_valid]
    if (len(bars) != 48 or price.shares.sum() != observed.volume
            or not np.isclose(price.amount.sum(), observed.amount, atol=.01, rtol=0)):
        raise ValueError("Minute witness does not reconcile with daily share and amount totals")
    raw = dict(zip(OHLC, np.round([price.open.iloc[0], price.high.max(), price.low.min(), price.close.iloc[-1]], 2), strict=True))
    cols = ["trade_date", "pre_close", "qfq_history_multiplier", "session_id", "observed_trade"]
    subsequent = pd.read_parquet(QFQ / relative(day.year), columns=cols,
                                 filters=[("instrument_id", "=", observed.instrument_id), ("trade_date", ">", day.date())])
    next_day = subsequent.loc[subsequent.observed_trade].sort_values("session_id").iloc[0]
    if not np.isclose(raw["close"], next_day.pre_close, atol=.00001, rtol=0):
        raise ValueError("The next session does not independently corroborate the minute close")
    raw["pct_chg"] = (raw["close"] / observed.pre_close - 1) * 100
    return {"instrument_id": observed.instrument_id, "trade_date": str(day.date()),
            "before": {name: float(observed[name]) for name in [*OHLC, "pct_chg"]},
            "proposed_source_repair": raw, "witness": meta,
            "matching_volume": int(observed.volume), "matching_amount": float(observed.amount),
            "next_observed_day": str(next_day.trade_date), "next_pre_close": float(next_day.pre_close),
            "false_forward_link_before": float(next_day.qfq_history_multiplier), "forward_link_after": 1.0}


def check_events(linked):
    path = ROOT / "data/a_share_full/adjustment_events.parquet"
    names = ["instrument_id", "effective_date", "forward_adjustment_factor"]
    events = pd.read_parquet(path, columns=names, filters=[("effective_date", "<", str(END))]).sort_values(names[:2])
    before = events.groupby("instrument_id").forward_adjustment_factor.shift()
    events = events.assign(factor_ratio=before / events.forward_adjustment_factor).dropna(subset=["factor_ratio"])
    events = events.loc[events.factor_ratio.ne(1)].rename(columns={"effective_date": "trade_date"})
    events.trade_date = pd.to_datetime(events.trade_date)
    matched = events.merge(linked, on=KEY, validate="one_to_one")
    error = 1e4 * (matched.qfq_history_multiplier / matched.factor_ratio - 1)
    return {"events_after_initial": len(events), "matched": len(matched), "within_1bp": int(error.abs().le(1).sum()),
            "within_5bp": int(error.abs().le(5).sum()), "examples": matched.assign(error_bp=error).loc[
                error.abs().nlargest(8).index].to_dict("records")}


def main():
    records, examples, company = [], [], []
    for year in range(2006, LAST + 1):
        frame = pd.read_parquet(QFQ / relative(year), columns=FIELDS)
        frame.trade_date = pd.to_datetime(frame.trade_date)
        frame = frame.loc[frame.canonical_security_day & frame.observed_trade].copy()
        company.append(frame.loc[frame.qfq_status.eq("linked"), [*KEY, "qfq_history_multiplier"]])
        if year < BEGIN:
            continue
        op, hi, lo, close = (frame[name] for name in OHLC)
        frame["invalid_ohlc"] = ~((lo > 0) & lo.le(op) & lo.le(close) & hi.ge(op) & hi.ge(close)
                                  & np.isfinite(frame[OHLC]).all(axis=1))
        frame["invalid_volume_amount"] = ~((frame.amount > 0) & (frame.volume > 0) & np.isfinite(frame.amount))
        frame["vwap_outside_1cent"] = (frame.vwap_est < lo - .01001) | (frame.vwap_est > hi + .01001)
        frame["vwap_outside_1pct"] = (frame.vwap_est < lo * .99) | (frame.vwap_est > hi * 1.01)
        frame["vwap_calc_bad"] = ~np.isclose(frame.amount / frame.volume, frame.vwap_est, atol=1e-12, rtol=1e-12)
        frame["turn_calc_bad"] = ~np.isclose(frame.turnover_ratio, frame.turn.div(100).where(frame.turn >= 0),
                                             atol=1e-14, rtol=1e-12, equal_nan=True)
        frame["turn_missing"] = frame.turnover_ratio.isna()
        frame["turn_over_one"] = frame.turnover_ratio.gt(1)
        frame["vwap_range_error"] = np.maximum(frame.vwap_est / hi - 1, 1 - frame.vwap_est / lo)
        frame["exchange"] = frame.instrument_id.str[:2]
        checks = ["invalid_ohlc", "invalid_volume_amount", "vwap_outside_1cent", "vwap_outside_1pct", "vwap_calc_bad",
                  "turn_calc_bad", "turn_missing", "turn_over_one"]
        for (exchange, source), rows in frame.groupby(["exchange", "source"]):
            records.append(dict(year=year, exchange=exchange, source=source, rows=len(rows),
                                **rows[checks].sum().astype(int).to_dict()))
        examples.append(frame.nlargest(4, "vwap_range_error")[[*KEY, "source", "volume", "amount", "low", "high",
                                                              "vwap_est", "vwap_range_error"]])
        if year == 2013:
            known = frame.loc[frame.instrument_id.eq("sz.000018") & frame.trade_date.eq("2013-06-21")]
            repair = verify_ohlc_anomaly(known.iloc[0])
    out = pd.concat(examples).nlargest(15, "vwap_range_error")
    result = {"holdout_accessed": False, "rows": records, "event_crosscheck": check_events(pd.concat(company)),
              "vwap_examples": out.to_dict("records"), "verified_price_repair": repair}
    OUTPUT.mkdir(exist_ok=True)
    save_json(OUTPUT / "daily_source_quality.json", json.loads(json.dumps(result, default=str)))
    print(pd.DataFrame(records).groupby("exchange").sum(numeric_only=True).drop(columns="year").to_string(), flush=True)
    print(repair, flush=True)


if __name__ == "__main__":
    main()
