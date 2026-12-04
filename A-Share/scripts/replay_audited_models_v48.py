"""Research-only fixed-five-day, strictly funded replay of fresh audited scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, time
import json
import os
import multiprocessing
from pathlib import Path
import time as walltime
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import load_settings, dec
from quant_research.scheduled_long_replay import Signal, SessionQuote
from quant_research.scheduled_long_replay_v48 import (
    ScheduledLongReplayV48,
    ReferenceAction,
)
from quant_research.listing_status import read_listing_notices, restrictions_at
from quant_research.research_review import digest
from run_close1d_research_replay import observed_bar
from analyze_framework_review_v35 import metrics
from fit_rich_factor_study import write_json

P = ROOT / os.environ.get(
    "AUDITED_RESEARCH_ROOT", "data/processed/a_share_audited_research_v48"
)
M = P / "models"
OUT = P / "backtests"
CONTEXT = {}


def selected_names(names, scores, quotes, limit=200):
    """Missing future execution observations must not cause ex-post backfilling."""
    order = np.lexsort((names, -scores))
    return [
        sid for sid in names[order] if quotes.get(sid) is None or not quotes[sid].no_buy
    ][:limit]


def prepare_market():
    path = P / "market.parquet"
    if path.exists():
        return
    raw = pd.read_parquet(P / "history.parquet").sort_values(
        ["security_id", "session_id"]
    )
    raw["sigma"] = raw.groupby("security_id", sort=False).qfq_status.transform(
        lambda x: np.nan
    )  # assigned from rebuilt factors below
    factor = pd.concat(
        [
            pd.read_parquet(
                P / f"daily/year={y}/data.parquet",
                columns=["security_id", "trade_date", "volatility_60d"],
            )
            for y in range(2010, 2025)
        ]
    )
    raw = raw.merge(
        factor, on=["security_id", "trade_date"], how="left", validate="one_to_one"
    ).sort_values(["security_id", "session_id"])
    raw["sigma"] = (
        raw.groupby("security_id", sort=False)
        .volatility_60d.transform(lambda x: x.ffill().shift())
        .fillna(0.02)
    )
    raw["adv"] = raw.groupby("security_id", sort=False).amount.transform(
        lambda x: x.fillna(0).rolling(20, min_periods=1).mean().shift()
    )
    # Under the declared reference-return proxy, stale halt quotes are carried;
    # an evidence-approved resumption reference normalizes units only once.
    raw["valuation_close"] = (
        raw.close.where(raw.observed_trade).groupby(raw.security_id, sort=False).ffill()
    )
    raw = raw.loc[raw.trade_date.ge("2020-01-01")].copy()
    raw["raw_close"] = raw.close
    raw["close"] = raw.valuation_close.fillna(raw.raw_close)
    old = P / "raw_windows.parquet"
    columns = [
        "security_id",
        "trade_date",
        "decision_quote",
        "low",
        "high",
        "shares",
        "amount",
        "quote_valid",
        "trades_valid",
        "prefix_zero",
    ]
    market = pd.read_parquet(old, columns=columns)
    market.trade_date = pd.to_datetime(market.trade_date).astype("datetime64[ns]")
    raw = raw.rename(
        columns={"amount": "daily_amount", "low": "daily_low", "high": "daily_high"}
    )
    merged = raw.merge(
        market, on=["security_id", "trade_date"], how="left", validate="one_to_one"
    )
    merged["first_trade_date"] = pd.NaT
    coverage = pd.read_parquet(
        ROOT / "data/a_share_full/instrument_coverage.parquet",
        columns=["instrument_id", "first_trade_date"],
        filters=[("first_trade_date", "<", "2025-01-01")],
    )
    first = coverage.set_index("instrument_id").first_trade_date
    merged["first_trade_date"] = pd.to_datetime(merged.first_trade_date).fillna(
        pd.to_datetime(merged.instrument_id.map(first))
    )
    assert (
        merged.trade_date.max() < pd.Timestamp("2025-01-01")
        and not merged.duplicated(["security_id", "trade_date"]).any()
    )
    merged.to_parquet(path, index=False)
    write_json(
        P / "market_manifest.json",
        dict(
            sha256=digest(path),
            source_sha256=digest(Path(__file__)),
            raw_window_parent_sha256=digest(old),
            holdout_accessed=False,
            risk="previous-session 60d rebuilt volatility carried when temporarily unavailable, fallback0.02; previous20-session actual amount mean",
            halt_valuation="Carry last observed close until evidence-linked resumption under reference-return proxy",
            restored_source_days=6,
        ),
    )
    print("New market staged", len(merged), flush=True)


def load_context():
    keys = pd.read_parquet(M / "inputs/keys.parquet")
    keys.trade_date = pd.to_datetime(keys.trade_date).astype("datetime64[ns]")
    mf = json.loads((M / "inputs/manifest.json").read_text())
    predictions = {
        (year, model): np.load(M / f"fold_{year}/{model}_scores.npy", mmap_mode="r")
        for year in range(2020, 2025)
        for model in ["ridge", "xgb"]
    }
    frame = pd.read_parquet(P / "market.parquet")
    frame.trade_date = pd.to_datetime(frame.trade_date).dt.date
    frame.first_trade_date = pd.to_datetime(frame.first_trade_date).dt.date
    days = sorted(frame.trade_date.unique())
    notices = read_listing_notices(
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        days[-1],
    )
    sessions = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet",
        columns=["cal_date", "is_open"],
        filters=[("cal_date", "<", "2025-01-01")],
    )
    all_days = sorted(
        pd.to_datetime(
            sessions.loc[sessions.is_open.astype(str).eq("1"), "cal_date"]
        ).dt.date
    )
    ordinals = {d: i for i, d in enumerate(all_days)}
    assert days == [
        d for d in all_days if d.year >= 2020
    ], "Backtest must replay every market session"
    markets = {}
    quotes = {}
    events = {}
    for n, (day, g) in enumerate(frame.groupby("trade_date", sort=True)):
        restriction = restrictions_at(notices, day)
        today = {r.security_id: r for r in g.itertuples(index=False)}
        quote = {}
        action = []
        for sid, row in today.items():
            b = observed_bar(
                row,
                None,
                time(14, 55),
                halted=not bool(row.observed_trade),
                session_ordinals=ordinals,
            )
            if b is not None:
                b = replace(
                    b,
                    daily_volatility=float(row.sigma),
                    average_daily_amount=(
                        float(row.adv) if np.isfinite(row.adv) else 0.0
                    ),
                )
            no_buy = (
                sid in restriction.no_buy or row.is_st != 0 or bool(row.prefix_zero)
                if pd.notna(row.prefix_zero)
                else sid in restriction.no_buy or row.is_st != 0
            )
            quote[sid] = SessionQuote(
                float(row.open),
                float(row.close),
                b,
                "tail",
                datetime.combine(day, time(14, 45)),
                no_buy=bool(no_buy),
                delisted=sid in restriction.closed,
            )
            if (
                row.qfq_status == "linked"
                and np.isfinite(row.qfq_history_multiplier)
                and abs(row.qfq_history_multiplier - 1) > 1e-10
            ):
                action.append(
                    ReferenceAction(
                        f"{day}:{sid}",
                        sid,
                        float(row.pre_close),
                        datetime.combine(day, time(9)),
                        row.action_evidence,
                    )
                )
        # A confirmed closure must also write down inventory after the ticker
        # has disappeared from the daily table. Missing quotes alone do not.
        for sid in restriction.closed:
            if sid not in quote:
                quote[sid] = SessionQuote(
                    float("nan"),
                    0.0,
                    None,
                    "tail",
                    datetime.combine(day, time(14, 45)),
                    no_buy=True,
                    no_sell=True,
                    delisted=True,
                )
        markets[day] = today
        quotes[day] = quote
        events[day] = action
        if n % 250 == 0:
            print("Prepared event-day", n, len(days), flush=True)
    CONTEXT.update(
        keys=keys,
        dates=keys.trade_date.to_numpy(),
        predictions=predictions,
        manifest=mf,
        days=days,
        markets=markets,
        quotes=quotes,
        actions=events,
    )


def simulate(task):
    fold, model = task
    label = "continuous" if fold is None else f"fold_{fold}"
    dest = OUT / label / model
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "receipt.json").exists():
        return json.loads((dest / "receipt.json").read_text())["result"]
    ctx = CONTEXT
    days = [d for d in ctx["days"] if d.year >= (2020 if fold is None else fold)]
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        participation=dec(0.05),
        max_participation=dec(0.05),
        average_fill_price=True,
        split_parent_orders=True,
        fee_scope="child",
        half_spread_tick_floor=dec(0.5),
        volatility_impact_coefficient=dec(0.5),
        st_exit_discount_bps=dec(50),
    )
    account = ScheduledLongReplayV48(
        days, settings, capital=1e8, horizon=5, mode="tail", entry_retry_sessions=1
    )
    start = walltime.monotonic()
    ids = ctx["keys"].security_id.to_numpy()
    dates = ctx["dates"]
    for i, day in enumerate(days):
        signal = None
        if i:
            previous = days[i - 1]
            year = previous.year if fold is None else fold
            first = ctx["manifest"]["folds"][str(year)]["first"]
            left, right = np.searchsorted(
                dates,
                [
                    np.datetime64(previous),
                    np.datetime64(previous) + np.timedelta64(1, "D"),
                ],
            )
            scores = ctx["predictions"][year, model][left - first : right - first]
            names = ids[left:right]
            chosen = selected_names(names, scores, ctx["quotes"][day])
            refs = {
                sid: float(ctx["markets"][previous][sid].raw_close)
                for sid in chosen
                if sid in ctx["markets"][previous]
            }
            chosen = [sid for sid in chosen if sid in refs and refs[sid] > 0]
            weights = {sid: 0.99 / len(chosen) for sid in chosen} if chosen else {}
            signal = Signal(i - 1, weights, refs)
        account.step(
            i, ctx["quotes"][day], signal, reference_actions=ctx["actions"][day]
        )
        if i and i % 250 == 0:
            print(
                label,
                model,
                "sessions",
                i,
                "seconds",
                round(walltime.monotonic() - start, 1),
                flush=True,
            )
    for name, data in [
        ("nav", account.bridges),
        ("positions", account.positions),
        ("sleeves", account.sleeves),
        ("orders", account.orders),
        ("fills", account.fills),
        ("intents", account.intents),
        ("actions", account.reference_events),
    ]:
        pd.DataFrame(data).to_parquet(dest / f"{name}.parquet", index=False)
    nav = pd.DataFrame(account.bridges)
    stats = metrics(
        nav.return_.to_numpy(), (nav.trade_date.iloc[-1] - nav.trade_date.iloc[0]).days
    )
    result = dict(
        model=model,
        fold=label,
        **stats,
        fees=float(nav.fees.sum()),
        fills=len(account.fills),
        actual_exposure=float((1 - nav.cash / nav.nav).iloc[20:].mean()),
        annual_turnover=sum(f["notional"] for f in account.fills)
        / float(nav.nav.mean())
        * 252
        / len(nav),
        sessions=len(nav),
        accounting_basis="evidence-approved reference-return proxy",
        corporate_events=len(account.reference_events),
    )
    write_json(
        dest / "receipt.json",
        dict(
            result=result,
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
            market_sha256=digest(P / "market.parquet"),
            inputs_sha256=digest(M / "inputs/manifest.json"),
            files={f.name: digest(f) for f in dest.glob("*.parquet")},
        ),
    )
    print("Completed new replay", result, flush=True)
    return result


def run(workers=8):
    assert json.loads((P / "acceptance.json").read_text())["research_dataset_passed"]
    prepare_market()
    load_context()
    tasks = [
        (year, model)
        for year in [None, 2020, 2021, 2022, 2023, 2024]
        for model in ["ridge", "xgb"]
    ]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(simulate, tasks))
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.workers)
