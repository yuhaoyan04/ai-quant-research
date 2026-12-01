"""Rebuild research-period endpoint prices directly from the frozen five-minute bars."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_research_data import BEGIN, END, LAST, MINUTES, OUTPUT, RAW, load_json, save_json, table


KEYS = ["instrument_id", "trade_date"]
AMOUNT_FIELDS = ["shares", "amount", "trades_valid"]


def check_partition(job, parts):
    number, accepted = job
    source = MINUTES / parts[str(int(number))]["path"]
    daily_quotes = ["open", "high", "low", "close"]
    cols = [*KEYS, "timestamp", *daily_quotes, "qfq_multiplier", "quote_valid", *AMOUNT_FIELDS]
    bars_table = pq.read_table(source, columns=cols, use_threads=False,
                          filters=[("trade_date", ">=", accepted.trade_date.min()),
                                   ("trade_date", "<=", accepted.trade_date.max())])
    minute = bars_table["timestamp"].to_numpy().astype("datetime64[m]")
    time = (minute - minute.astype("datetime64[D]")).astype(int)
    tail = np.isin(time, [895, 900])
    bars = bars_table.filter(tail).to_pandas()
    accepted = accepted.set_index(KEYS)
    bars["trade_date"] = bars.trade_date.astype(accepted.index.levels[1].dtype)
    bars = bars.assign(minute=time[tail]).set_index(KEYS)
    bars = bars.loc[bars.index.isin(accepted.index)]
    near = bars.loc[bars.minute.eq(895)].reindex(accepted.index)
    p0 = accepted.preclose1455
    bad_near = p0.notna() & (~near.quote_valid.eq(True) | ~np.isclose(
        near.close * near.qfq_multiplier, p0, atol=2e-10, rtol=1e-11))
    grouped = bars.groupby(level=KEYS, sort=False)
    totals = grouped.agg(shares=("shares", "sum"), amount=("amount", "sum"), usable=("trades_valid", "all"),
                         multiplier=("qfq_multiplier", "first"), windows=("minute", "nunique")).reindex(accepted.index)
    p1 = accepted.tail_vwap
    expected_vwap = totals.amount / totals.shares.where(totals.shares.gt(0)) * totals.multiplier
    bad_tail = p1.notna() & (~totals.usable.eq(True) | ~np.isclose(expected_vwap, p1, atol=2e-10, rtol=1e-11))
    no_print = p0.notna() & near.shares.eq(0)
    missing_volume = p0.notna() & (near.shares.isna() | ~near.trades_valid.eq(True))
    below = (near.close < accepted.low - .01001) | (near.close > accepted.high + .01001)
    raw_vwap = totals.amount / totals.shares.where(totals.shares.gt(0))
    tail_outside = (raw_vwap < accepted.low - .01001) | (raw_vwap > accepted.high + .01001)
    sample = bars_table.filter(bars_table["shares"].to_numpy() > 0).select([*KEYS, "timestamp", *daily_quotes, "quote_valid"])
    observed = sample.to_pandas().loc[lambda q: q.quote_valid].sort_values("timestamp", kind="stable")
    observed["trade_date"] = observed.trade_date.astype(accepted.index.levels[1].dtype)
    observed = observed.groupby(KEYS, sort=False).agg(open=("open", "first"), high=("high", "max"),
                                                        low=("low", "min"), close=("close", "last")).reindex(accepted.index)
    full = accepted.bars_present.eq(48)
    price_disagreement = (observed[daily_quotes] - accepted[daily_quotes]).abs().gt(.01001).where(full, False)
    stats = {"rows": len(accepted), "near_prices": int(p0.notna().sum()), "vwap_prices": int(p1.notna().sum()),
             "near_price_mismatch": int(bad_near.sum()), "vwap_mismatch": int(bad_tail.sum()),
             "near_no_print": int(no_print.sum()), "near_invalid_or_missing_volume": int(missing_volume.sum()),
             "vwap_one_print_window": int((p1.notna() & totals.windows.eq(1)).sum()),
             "complete_grid_days": int(full.sum()), "complete_grid_any_ohlc_disagreement": int(price_disagreement.any(axis=1).sum()),
             **{f"complete_grid_disagreement_{name}": int(price_disagreement[name].sum()) for name in daily_quotes},
             "near_outside_daily_range": int((p0.notna() & below).sum()),
             "vwap_outside_daily_range": int((p1.notna() & tail_outside).sum())}
    warnings = accepted.index[bad_near | bad_tail].tolist()[:3]
    example = [{"bar_partition": int(number), "instrument_id": code, "date": str(day.date())} for code, day in warnings]
    quality = pd.DataFrame({"near_zero_shares": no_print, "near_invalid_volume": missing_volume,
                            "near_outside_daily_range": p0.notna() & below,
                            "tail_outside_daily_range": p1.notna() & tail_outside,
                            "raw_near": near.close, "raw_tail": raw_vwap, "raw_daily_low": accepted.low,
                            "raw_daily_high": accepted.high})
    flagged = quality.loc[quality.iloc[:, :4].any(axis=1)].reset_index()
    return stats, example, flagged


def main():
    manifest = load_json(MINUTES / "manifest.json")
    date_range = [("trade_date", ">=", pd.Timestamp(f"{BEGIN}-01-01")),
                  ("trade_date", "<", pd.Timestamp(str(END)))]
    index = pd.read_parquet(MINUTES / manifest["security_days"], filters=date_range,
                            columns=[*KEYS, "preclose1455", "tail_vwap", "bar_partition", "bars_present"])
    if index.duplicated(KEYS).any():
        raise ValueError("Duplicate accepted minute endpoints")
    daily = load_json(RAW / "manifest.json")
    fields = [*KEYS, "open", "high", "low", "close"]
    bounds = pd.concat([table(RAW, daily, year, fields).to_pandas(date_as_object=False)
                        for year in range(BEGIN, LAST + 1)], ignore_index=True)
    bounds["trade_date"] = bounds.trade_date.astype(index.trade_date.dtype)
    index = index.merge(bounds, on=KEYS, how="left", validate="one_to_one")
    if index["low"].isna().any():
        raise ValueError("Accepted minute entry has no corresponding daily bounds")
    jobs = index.groupby("bar_partition", sort=False)
    print(f"Rebuilding endpoint prices for {len(index):,} security-days in {len(jobs):,} parts", flush=True)
    summary, examples, affected = Counter(), [], []
    with ThreadPoolExecutor(max_workers=24) as pool:
        result = pool.map(lambda job: check_partition(job, manifest["bar_partitions"]), jobs)
        for i, (stats, example, zero) in enumerate(result, 1):
            summary.update(stats)
            if len(examples) < 20:
                examples.extend(example)
            if not zero.empty:
                affected.append(zero)
            if i % 2_000 == 0:
                print(f"{i:,}/{len(jobs):,} endpoint partitions", dict(summary), flush=True)
    OUTPUT.mkdir(exist_ok=True)
    if affected:
        pd.concat(affected, ignore_index=True).to_parquet(OUTPUT / "endpoint_quality_flags.parquet", index=False)
    receipt = {"holdout_accessed": False, "partitions": len(jobs), **summary, "mismatch_examples": examples}
    save_json(OUTPUT / "intraday_endpoints.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
