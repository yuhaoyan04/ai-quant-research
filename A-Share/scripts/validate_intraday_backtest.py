"""Exercise the replay against two-session orders on frozen 2020–2024 minute bars."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, datetime, time
from decimal import Decimal, ROUND_HALF_UP
import json
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import CONFIG, Bar, Order, Replay, child_size, load_settings


DATA = ROOT / "data/processed"
MINUTES = DATA / "a_share_research_20060104_20261125_v1/five_minute"
INPUT = DATA / "a_share_close1d_baselines_v2/rankx/fold=2020/scores.parquet"
DAILY = DATA / "a_share_daily_20100104_20261125_median_v2"
OUTPUT = DATA / "a_share_intraday_replay_v1_validation.json"
KEY = ["instrument_id", "trade_date"]


def cases() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    columns = ["security_id", "instrument_id", "trade_date", "available_date", "direction_equal_score"]
    scores = pd.read_parquet(INPUT, columns=columns)
    signals = pd.to_datetime(scores["trade_date"])
    chosen = signals.groupby(signals.dt.to_period("M")).min()
    top = scores.loc[signals.isin(chosen)].sort_values(
        ["trade_date", "direction_equal_score", "security_id"], ascending=[True, False, True])
    top = top.groupby("trade_date").head(100).rename(columns={"trade_date": "signal_date", "available_date": "trade_date"})
    calendar = pd.read_parquet(ROOT / "data/a_share_full/calendar.parquet", filters=[("is_open", "=", "1")])
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar["cal_date"])).sort_values()
    top["trade_date"] = pd.to_datetime(top["trade_date"])
    top["signal_date"] = pd.to_datetime(top["signal_date"])
    slots = sessions.get_indexer(top["trade_date"])
    if np.any(slots < 1) or not np.array_equal(sessions[slots - 1].to_numpy(), top["signal_date"].to_numpy()):
        raise ValueError("Score availability does not follow the market calendar")
    top["retry_date"] = sessions[slots + 1]
    if len(top) != 6_000 or top["retry_date"].max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Expected 60 monthly samples inside the research range")
    return top, sessions


def historical_bars(needed: pd.DataFrame, workers: int) -> dict:
    manifest = json.loads((MINUTES / "manifest.json").read_text(encoding="utf-8"))
    idx = pd.read_parquet(MINUTES / manifest["security_days"], columns=[*KEY, "bar_partition"],
                          filters=[("trade_date", "in", list(needed.trade_date.unique()))])
    idx["trade_date"] = pd.to_datetime(idx["trade_date"])
    hits = needed.merge(idx, on=KEY, how="inner", validate="one_to_one")

    def extract(item):
        part, requested = item
        file = MINUTES / manifest["bar_partitions"][str(int(part))]["path"]
        cols = [*KEY, "security_id", "timestamp", "close", "low", "high", "shares", "amount", "quote_valid", "trades_valid"]
        bars = pq.ParquetFile(file).read(columns=cols, use_threads=False).to_pandas()
        bars["trade_date"] = pd.to_datetime(bars["trade_date"])
        clock = bars["timestamp"].dt.strftime("%H:%M")
        bars = bars.loc[clock.isin(["14:45", "14:55"])]
        return bars.merge(requested[KEY], on=KEY, how="inner", validate="many_to_one")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fragments = list(pool.map(extract, hits.groupby("bar_partition", sort=False)))
    banks = pd.concat(fragments, ignore_index=True)
    if banks.duplicated([*KEY, "timestamp"]).any():
        raise ValueError("Multiple selected bars for one security and timestamp")
    return {(row.instrument_id, row.trade_date, row.timestamp.time()): row
            for row in banks.itertuples(index=False)}


def history(needed: pd.DataFrame) -> dict:
    cols = [*KEY, "close", "pre_close", "is_st", "observed_trade", "trade_status",
            "qfq_log_scale", "qfq_segment_start_session"]
    tables = []
    for year, group in needed.groupby(needed["trade_date"].dt.year):
        file = DAILY / f"daily/year={year}/data.parquet"
        found = pd.read_parquet(file, columns=cols, filters=[
            ("trade_date", "in", list(group["trade_date"].dt.date.unique()))])
        found["trade_date"] = pd.to_datetime(found["trade_date"])
        tables.append(found.merge(group, on=KEY, how="inner", validate="one_to_one"))
    result = pd.concat(tables, ignore_index=True)
    return {(row.instrument_id, row.trade_date): row for row in result.itertuples(index=False)}


def tick(value: Decimal) -> Decimal:
    return value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def observed_window(row, daily, prior, listing_age: int | None) -> Bar | None:
    if row is None:
        return None
    code = row.instrument_id
    d = row.trade_date.date()
    lower = upper = None
    rate = None
    if (daily is not None and isfinite(daily.pre_close) and daily.pre_close > 0
            and listing_age is not None and listing_age >= 30):
        if code.startswith("bj."):
            rate = Decimal(".30")
        elif code.startswith("sh.688") or code.startswith(("sz.300", "sz.301")) and d >= date(2020, 8, 24):
            rate = Decimal(".20")
        elif prior is not None and pd.notna(prior.is_st) and daily.is_st == prior.is_st:
            rate = Decimal(".05") if prior.is_st else Decimal(".10")
        if rate is not None:
            ref = Decimal(str(daily.pre_close))
            lower, upper = tick(ref * (1 - rate)), tick(ref * (1 + rate))
            # A 1-cent band is the minimum price-limit distance.
            lower, upper = max(Decimal(".01"), min(lower, tick(ref) - Decimal(".01"))), max(upper, tick(ref) + Decimal(".01"))
    valid = (row.quote_valid and row.trades_valid and pd.notna(row.shares)
             and isfinite(row.amount) and isfinite(row.low) and isfinite(row.high))
    return Bar(row.security_id, code, row.timestamp.to_pydatetime(), int(row.shares) if valid else 0,
               row.amount, float(tick(Decimal(str(row.low)))) if valid else row.low,
               float(tick(Decimal(str(row.high)))) if valid else row.high,
               valid, rate is not None, None if lower is None else float(lower), None if upper is None else float(upper),
               daily is not None and daily.trade_status == 0)


def check_fee(fill, mode: str) -> None:
    notional = fill.notional
    day = fill.day
    if mode == "fixed_20bp":
        assert fill.fees.total == tick(notional / 1_000) == fill.fees.fixed
        return
    transfer_rate = (Decimal(".00001") if day >= date(2022, 4, 29) else
                     Decimal(".000025") if fill.instrument_id.startswith("bj.") else Decimal(".00002"))
    duty = Decimal(".001") if day < date(2023, 8, 28) else Decimal(".0005")
    if fill.instrument_id.startswith("bj."):
        handling = ".000125" if day >= date(2023, 8, 28) else ".00025" if day >= date(2022, 12, 1) else ".0005"
    else:
        handling = ".0000341" if day >= date(2023, 8, 28) else ".0000487"
    assert fill.fees.handling_in_commission == tick(notional * Decimal(handling))
    assert fill.fees.regulatory_in_commission == tick(notional * Decimal(".00002"))
    assert fill.fees.stamp == (tick(notional * duty) if fill.side == "sell" else 0)
    assert fill.fees.transfer == tick(notional * transfer_rate)
    assert fill.fees.commission == max(Decimal(5), tick(notional * Decimal(".0002313"))
                                       + fill.fees.handling_in_commission + fill.fees.regulatory_in_commission)
    assert fill.fees.total == fill.fees.commission + fill.fees.stamp + fill.fees.transfer


def verify_case(settings, mode: str, side: str, order: Order, first: date, second: date,
                bars: tuple[Bar | None, Bar | None], marks: tuple[float, float]):
    code = order.security_id
    cash0 = Decimal(120_000) if side == "buy" else Decimal(0)
    inv0 = 0 if side == "buy" else order.shares
    replay = Replay(settings, initial_cash=cash0, initial_positions={code: inv0} if inv0 else {})
    cash, inventory, remaining = cash0, inv0, order.shares
    verified = []
    for i, day in enumerate((first, second)):
        replay.begin(day)
        if i == 0:
            replay.submit(order)
        fills = replay.execute([] if bars[i] is None else [bars[i]])
        mark = replay.close({code: marks[i]})
        assert len(fills) <= 1
        if fills:
            b = bars[i]
            f = fills[0]
            assert f.shares <= min(remaining, int(settings.participation * b.shares)) and f.shares > 0
            assert f.window_vwap == Decimal(str(b.amount)) / b.shares
            assert f.execution_slippage >= 0
            sign = 1 if side == "buy" else -1
            assert abs(f.market_move + f.execution_slippage - sign * f.shares * (f.price - f.reference_price)) < Decimal("1e-18")
            check_fee(f, mode)
            inventory += sign * f.shares
            cash -= sign * f.notional + f.fees.total
            remaining -= f.shares
            verified.append(asdict(f) | {"market_move": f.market_move, "execution_slippage": f.execution_slippage})
        assert replay.positions.get(code, 0) == inventory and inventory >= 0
        assert replay.pending.get(order.order_id, 0) == remaining and remaining >= 0
        assert replay.cash == cash and cash >= 0
        assert mark.nav == cash + tick(inventory * Decimal(str(marks[i])))
    events = [x for x in replay.events if x.status != "submitted"]
    return replay, events, verified


def run(output: Path, workers: int) -> None:
    version_files = {"config": CONFIG, "engine": ROOT / "src/quant_research/intraday_backtest.py",
                     "runner": Path(__file__)}
    revisions = {key: sha256_file(path) for key, path in version_files.items()}
    top, _ = cases()
    universe = pd.concat([top[["instrument_id", c]].rename(columns={c: "trade_date"})
                          for c in ("signal_date", "trade_date", "retry_date")], ignore_index=True).drop_duplicates()
    minute_keys = pd.concat([top[["instrument_id", c]].rename(columns={c: "trade_date"})
                             for c in ("trade_date", "retry_date")], ignore_index=True).drop_duplicates()
    bars = historical_bars(minute_keys, workers)
    daily = history(universe)
    listing = pd.read_parquet(ROOT / "data/a_share_full/instrument_coverage.parquet",
                             columns=["instrument_id", "first_trade_date"])
    age_map = dict(zip(listing.instrument_id, pd.to_datetime(listing.first_trade_date), strict=True))
    specifications = (("historical_vwap_5", .05, "vwap_only", "historical"),
                      ("historical_adverse_1", .01, "adverse", "historical"),
                      ("historical_adverse_5", .05, "adverse", "historical"),
                      ("historical_adverse_10", .10, "adverse", "historical"),
                      ("fixed_20bp_vwap_5", .05, "vwap_only", "fixed_20bp"))
    contexts = {n: (load_settings(participation=p, slippage=s, fee_mode=f), f) for n, p, s, f in specifications}
    counts = {scenario: Counter() for scenario in contexts}
    quantities = {scenario: Counter() for scenario in contexts}
    costs = {scenario: Counter() for scenario in contexts}
    dropped = Counter()
    example = None
    for row in top.itertuples(index=False):
        code, sid = row.instrument_id, row.security_id
        d1, d2 = row.trade_date, row.retry_date
        a, b, signal = (daily.get((code, d)) for d in (d1, d2, row.signal_date))
        before = bars.get((code, d1, time(14, 45)))
        if before is None or not before.quote_valid or before.security_id != sid or not np.isfinite(before.close) or before.close <= 0:
            dropped["no_preorder_quote"] += 1
            continue
        if a is None or b is None or not all(np.isfinite(x.close) and x.close > 0 for x in (a, b)):
            dropped["no_two_closing_marks"] += 1
            continue
        if (not all(np.isfinite(x.qfq_log_scale) for x in (a, b))
                or a.qfq_segment_start_session != b.qfq_segment_start_session
                or abs(a.qfq_log_scale - b.qfq_log_scale) > 1e-10):
            dropped["unverified_share_action_or_segment_break"] += 1
            continue
        def window(d, fields, prior):
            started = age_map.get(code)
            return observed_window(bars.get((code, d, time(14, 55))), fields, prior,
                                   (d - started).days if pd.notna(started) else None)
        windows = (window(d1, a, signal), window(d2, b, a))
        if any(v and v.security_id != sid for v in windows):
            dropped["identifier_changed"] += 1
            continue
        requested = child_size(code, "buy", int(100_000 / before.close), 0)
        if not requested:
            dropped["order_below_minimum_lot"] += 1
            continue
        for side in ("buy", "sell"):
            # Keep a pre-submitted 1% protection limit throughout the two-session case.
            limit = tick(Decimal(str(before.close)) * (Decimal("1.01") if side == "buy" else Decimal(".99")))
            order = Order("order", sid, code, side, requested, row.signal_date.date(),
                          d1.replace(hour=14, minute=49).to_pydatetime(), before.timestamp.to_pydatetime(),
                          before.close, float(limit))
            for name, (settings, mode) in contexts.items():
                replay, events, fills = verify_case(settings, mode, side, order, d1.date(), d2.date(), windows,
                                                    (a.close, b.close))
                for event in events:
                    counts[name][f"window_{event.status}"] += 1
                    if event.reason: counts[name][f"reason_{event.reason}"] += 1
                counts[name]["orders"] += 1
                counts[name]["orders_completed"] += not replay.pending
                counts[name]["retry_with_fill"] += len(events) == 2 and events[-1].filled > 0
                quantities[name]["submitted"] += requested
                quantities[name]["filled"] += requested - replay.pending.get(order.order_id, 0)
                for f in replay.fills:
                    costs[name]["commission"] += f.fees.commission
                    costs[name]["handling_in_commission"] += f.fees.handling_in_commission
                    costs[name]["regulatory_in_commission"] += f.fees.regulatory_in_commission
                    costs[name]["stamp"] += f.fees.stamp
                    costs[name]["transfer"] += f.fees.transfer
                    costs[name]["fixed"] += f.fees.fixed
                    costs[name]["market_move"] += f.market_move
                    costs[name]["execution_slippage"] += f.execution_slippage
                    costs[name]["vwap_notional"] += f.window_vwap * f.shares
                if (example is None and name == "historical_adverse_5" and len(fills) == 2
                        and events[0].status == "partial" and events[0].reason == "volume_capacity"):
                    example = {"order": asdict(order), "events": [asdict(x) for x in events], "fills": fills,
                               "bars": [asdict(v) if v else None for v in windows]}
    if any(sha256_file(path) != revisions[key] for key, path in version_files.items()):
        raise ValueError("Replay implementation or settings changed during validation")
    result = {"implementation_sha256": revisions, "source_scores_sha256": sha256_file(INPUT),
              "minute_manifest_sha256": sha256_file(MINUTES / "manifest.json"),
              "monthly_dates": 60, "candidate_security_days": len(top), "skipped_test_cases": dict(dropped),
              "bar_metrics": {k: dict(v) for k, v in counts.items()}, "share_totals": {k: dict(v) for k, v in quantities.items()},
              "cost_totals_cny": {k: dict(v) for k, v in costs.items()}, "partial_fill_example": example,
              "checks": ["order_share_conservation", "window_volume_cap", "exact_bookkeeping", "per_fill_effective_fees",
                         "slippage_decomposition"], "holdout_accessed": False}
    if example is None or any(v["orders"] < 10_000 for v in counts.values()):
        raise ValueError("A large historical sample and a partial-fill retry example are required")
    with exclusive_lock(output.with_suffix(".lock")):
        partial = output.with_suffix(".partial")
        partial.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        partial.replace(output)
    for name, stats in counts.items():
        print(name, stats["orders"], stats["window_partial"], stats["retry_with_fill"], stats["orders_completed"])
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    run(args.output, args.workers)
