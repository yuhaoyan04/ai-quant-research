"""Measure the propagation of the independently corroborated daily OHLC repair."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from audit_research_data import BEGIN, DATA, END, LAST, MINUTES, OUTPUT, PIT, QFQ, RAW, calendar, equal, load_json, relative, save_json
from audit_research_factors import NAMES, benchmark, reconstruct
from build_daily_research_panel import TARGETS
from quant_research.daily_execution_labels import scheduled
from quant_research.daily_qfq import adjust_partition
from quant_research.close1d_preprocessing import transform_day


DEST = DATA / "a_share_verified_daily_repair_impact_v1"


def corrected_pair(receipt):
    sid = receipt["instrument_id"]
    parts = [pq.read_table(PIT / relative(year), filters=[("security_id", "=", sid)]) for year in range(2006, LAST + 1)]
    original = pa.concat_tables(parts).sort_by("session_id")
    position = np.flatnonzero(original["trade_date"].to_numpy() == np.datetime64(receipt["trade_date"]))
    if len(position) != 1:
        raise ValueError("Expected one independently corroborated correction row")
    i = position[0]
    corrected = original
    fixes = receipt["proposed_source_repair"]
    for name, value in {**fixes, "return_1d": fixes["pct_chg"] / 100.}.items():
        field = original.schema.field(name)
        values = original[name].to_numpy().copy()
        if name in receipt["before"] and values[i] != receipt["before"][name]:
            raise ValueError(f"Correction witness differs from original {name}")
        values[i] = value
        corrected = corrected.set_column(corrected.schema.get_field_index(name), field,
                                         pa.array(values, type=field.type, from_pandas=True))
    return adjust_partition(original, {})[0], adjust_partition(corrected, {})[0]


def compare(before, after, dates, fields, *, rtol, atol):
    deltas = []
    for field in fields:
        old, new = np.asarray(before[field], dtype=float), np.asarray(after[field], dtype=float)
        changed = ~np.isclose(old, new, equal_nan=True, atol=atol, rtol=rtol)
        deltas.append(pd.DataFrame({"trade_date": dates[changed], "field": field,
                                    "before": old[changed], "after": new[changed]}))
    return pd.concat(deltas, ignore_index=True)


def label_versions(before, after, days, sid):
    m = load_json(MINUTES / "manifest.json")
    quotes = pq.read_table(MINUTES / m["security_days"],
                           columns=["instrument_id", "trade_date", "preclose1455", "tail_vwap"],
                           filters=[("instrument_id", "=", sid), ("trade_date", "<", pd.Timestamp(str(END)))]).to_pandas()
    keys = ["instrument_id", "trade_date"]
    day = before.select(keys).to_pandas(date_as_object=False)
    day["scale_change"] = np.exp(after["qfq_log_scale"].to_numpy() - before["qfq_log_scale"].to_numpy())
    prices = quotes.merge(day, on=keys, how="left", validate="one_to_one")
    if prices.scale_change.isna().any():
        raise ValueError("Minute endpoints without linked daily prices")
    def run(table, scale):
        fields = {"auction": None}
        for key in ("preclose1455", "tail_vwap"):
            match = prices[[*keys, key]].dropna(subset=[key]).copy()
            match[key] *= scale if np.isscalar(scale) else scale.loc[match.index]
            fields[key] = match
        return scheduled(table, days, fields, daily_fallbacks=True, adjusted_minute=True).to_pandas(date_as_object=False).rename(columns=TARGETS)
    return run(before, 1.), run(after, prices.scale_change)


def cross_section_impact(factor_deltas, sid):
    impacted = factor_deltas.pivot(index="trade_date", columns="field", values="after")
    records = {"rankx_other_rows": 0, "zscore_other_rows": 0, "rankx_other_cells": 0, "zscore_other_cells": 0}
    for year, group in impacted.groupby(impacted.index.year):
        fields = group.columns[group.notna().any()]
        data = pq.read_table(RAW / relative(year), columns=["trade_date", "security_id", *fields],
                             filters=[("trade_date", "in", group.index.date.tolist())]).to_pandas(date_as_object=False)
        for day, matrix in data.groupby("trade_date", sort=False):
            fixes = factor_deltas.loc[factor_deltas.trade_date.eq(day)].set_index("field").after
            cols = fixes.index.intersection(fields)
            ids = matrix.security_id.eq(sid).to_numpy()
            old = matrix[cols].to_numpy().copy()
            revised = old.copy()
            revised[ids] = fixes.loc[cols].to_numpy()
            for values in (old, revised):
                for column in values.T:
                    finite = column[np.isfinite(column)]
                    column[np.isnan(column)] = np.median(finite) if len(finite) else 0.
            for name, old_values, new_values in zip(("rankx", "zscore"), transform_day(old), transform_day(revised), strict=True):
                change = np.abs(old_values[~ids] - new_values[~ids]) > 1e-8
                records[f"{name}_other_rows"] += int(change.any(axis=1).sum())
                records[f"{name}_other_cells"] += int(change.sum())
    return records


def scan_similar_links():
    daily = ["instrument_id", "trade_date", "open", "high", "low", "close", "volume", "amount"]
    fields = [*daily, "security_id", "pre_close", "qfq_history_multiplier"]
    active = pd.concat([pd.read_parquet(QFQ / relative(year), columns=fields,
                                      filters=[("observed_trade", "=", True), ("canonical_security_day", "=", True)])
                        for year in range(BEGIN - 1, LAST + 1)], ignore_index=True).sort_values(["security_id", "trade_date"])
    previous = active[daily].shift().add_prefix("prior_")
    scaled = (active.security_id.eq(active.security_id.shift()) & active.qfq_history_multiplier.notna()
              & active.qfq_history_multiplier.ne(1) & pd.to_datetime(previous.prior_trade_date).dt.year.ge(BEGIN))
    single_price = (previous.prior_open.eq(previous.prior_close) & previous.prior_high.eq(previous.prior_close)
                    & previous.prior_low.eq(previous.prior_close))
    group = active.loc[scaled & single_price, ["security_id", "trade_date", "pre_close"]].join(previous)
    del active, previous
    m = load_json(MINUTES / "manifest.json")
    index = pd.read_parquet(MINUTES / m["security_days"], columns=["instrument_id", "trade_date", "bar_partition"],
                            filters=[("trade_date", ">=", pd.Timestamp(f"{BEGIN}-01-01")),
                                     ("trade_date", "<", pd.Timestamp(str(END))),
                                     ("instrument_id", "in", group.prior_instrument_id.unique().tolist())])
    group["prior_trade_date"] = pd.to_datetime(group.prior_trade_date)
    checks = group.merge(index.rename(columns={"instrument_id": "prior_instrument_id", "trade_date": "prior_trade_date"}),
                         on=["prior_instrument_id", "prior_trade_date"], how="left", validate="one_to_one")
    status, last_close = [], []
    for r in checks.itertuples(index=False):
        if pd.isna(r.bar_partition):
            status.append("no_minute_archive")
            last_close.append(None)
            continue
        path = MINUTES / m["bar_partitions"][str(int(r.bar_partition))]["path"]
        bars = pd.read_parquet(path, columns=["timestamp", "close", "shares", "amount", "quote_valid", "trades_valid"],
                               filters=[("instrument_id", "=", r.prior_instrument_id), ("trade_date", "=", r.prior_trade_date)])
        traded = bars.loc[bars.shares.gt(0) & bars.quote_valid & bars.trades_valid].sort_values("timestamp")
        close = None if traded.empty else round(traded.close.iloc[-1], 2)
        last_close.append(close)
        if len(bars) != 48 or traded.empty or not np.isclose(traded.amount.sum(), r.prior_amount, atol=.01, rtol=0) or traded.shares.sum() != r.prior_volume:
            status.append("no_exact_volume_amount_witness")
            continue
        if close == round(r.prior_close, 2):
            status.append("minute_close_matches_daily")
        elif close == round(r.pre_close, 2):
            status.append("same_pattern_confirmed")
        else:
            status.append("different_price_disagreement")
    checks = checks.assign(result=status, minute_last_close=last_close)
    checks.to_parquet(DEST / "similar_link_scan.parquet", index=False)
    missing = checks.loc[checks.result.eq("no_exact_volume_amount_witness")]
    return {"nontrivial_links": int(scaled.sum()), "candidates": len(checks), "counts": checks.result.value_counts().to_dict(),
            "partial_witness_matches_daily_close": int(missing.minute_last_close.eq(missing.prior_close.round(2)).sum()),
            "confirmed": checks.loc[checks.result.eq("same_pattern_confirmed"), "security_id"].tolist()}


def main():
    source = load_json(OUTPUT / "daily_source_quality.json")
    receipt = source["verified_price_repair"]
    sid = receipt["instrument_id"]
    before, after = corrected_pair(receipt)
    days = calendar()
    active = before["observed_trade"].to_numpy() & before["canonical_security_day"].to_numpy()
    traded_date = pd.to_datetime(before["trade_date"].to_numpy()[active])
    market = benchmark(days)
    left, right = (reconstruct(t.filter(pa.array(active)).to_pandas(), market) for t in (before, after))
    factors = compare(left, right, traded_date, NAMES, rtol=1e-6, atol=1e-8)
    factors = factors.loc[factors.trade_date.dt.year.ge(BEGIN)].sort_values(["trade_date", "field"])
    old, new = label_versions(before, after, days, sid)
    names = load_json(RAW / "manifest.json")["target_columns"]
    dates = pd.to_datetime(old.trade_date)
    labels = compare(old, new, dates, names, rtol=1e-10, atol=1e-12)
    labels = labels.loc[labels.trade_date.dt.year.ge(BEGIN)].sort_values(["trade_date", "field"])
    for year, group in labels.groupby(labels.trade_date.dt.year):
        stored = pq.read_table(RAW / relative(year), columns=["trade_date", *names],
                               filters=[("security_id", "=", sid), ("trade_date", "in", group.trade_date.dt.date.unique().tolist())])
        original = stored.to_pandas(date_as_object=False).set_index("trade_date")
        for row in group.itertuples(index=False):
            equal(np.array([original.at[row.trade_date, row.field]]), np.array([row.before]), row.field,
                  atol=1e-12, rtol=1e-10)
    DEST.mkdir(exist_ok=True)
    for name, delta in (("factor_changes", factors), ("label_changes", labels)):
        delta.assign(security_id=sid).to_parquet(DEST / f"{name}.parquet", index=False)
    report = {"holdout_accessed": False, "security_id": sid, "source_repair": receipt,
              "changed_labels": len(labels), "label_signal_days": labels.trade_date.nunique(),
              "labels_by_field": labels.groupby("field").size().to_dict(),
              "label_signal_range": [str(x.date()) for x in (labels.trade_date.min(), labels.trade_date.max())],
              "changed_factor_cells": len(factors), "factor_signal_days": factors.trade_date.nunique(),
              "factor_signal_range": [str(x.date()) for x in (factors.trade_date.min(), factors.trade_date.max())],
              "cross_section": cross_section_impact(factors, sid), "same_pattern_scan": scan_similar_links()}
    save_json(DEST / "manifest.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
