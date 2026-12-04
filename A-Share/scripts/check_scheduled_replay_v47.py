"""Real 2024 Moutai interface replay: bookkeeping evidence, not an alpha test."""

from dataclasses import replace
from datetime import datetime, time
from pathlib import Path
import json
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import load_settings, Bar, dec
from quant_research.scheduled_long_replay import (
    ScheduledLongReplay,
    Signal,
    SessionQuote,
)
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_execution_timeline_v47/replay_case"
SID = "sh.600519"


def run():
    P.mkdir(parents=True, exist_ok=True)
    root = ROOT / "data/processed/a_share_repaired_research_v24/daily"
    cols = [
        "instrument_id",
        "trade_date",
        "open",
        "close",
        "pre_close",
        "amount",
        "volume",
        "is_st",
        "observed_trade",
    ]
    d = pd.concat(
        [
            pd.read_parquet(
                root / f"year={y}/data.parquet",
                columns=cols,
                filters=[
                    ("instrument_id", "=", SID),
                    ("trade_date", ">=", pd.Timestamp("2023-11-01")),
                    ("trade_date", "<=", pd.Timestamp("2024-01-31")),
                ],
            )
            for y in [2023, 2024]
        ]
    )
    d.trade_date = pd.to_datetime(d.trade_date)
    d = d.sort_values("trade_date")
    d["adv"] = d.amount.shift().rolling(20, min_periods=20).mean()
    d["sigma"] = d.close.pct_change().shift().rolling(20, min_periods=20).std(ddof=0)
    d["volume_est"] = d.volume.shift().rolling(20, min_periods=20).median() * 0.01
    sample = d.loc[d.trade_date.ge("2024-01-01")].copy()
    assert sample.trade_date.max() < pd.Timestamp("2025-01-01")
    base = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
    index = pd.read_parquet(
        base / "security_days.parquet",
        filters=[
            ("instrument_id", "=", SID),
            ("trade_date", ">=", pd.Timestamp("2024-01-01")),
            ("trade_date", "<=", pd.Timestamp("2024-01-31")),
        ],
    )
    manifest = json.loads((base / "manifest.json").read_text())
    bars = []
    inputs = {}
    for part in index.bar_partition.unique():
        path = base / manifest["bar_partitions"][str(int(part))]["path"]
        f = pd.read_parquet(
            path,
            filters=[
                ("instrument_id", "=", SID),
                ("trade_date", ">=", pd.Timestamp("2024-01-01")),
                ("trade_date", "<=", pd.Timestamp("2024-01-31")),
            ],
        )
        bars.append(f.loc[f.timestamp.dt.strftime("%H:%M").eq("14:55")])
        inputs[str(path.relative_to(ROOT))] = digest(path)
    tail = pd.concat(bars).set_index("trade_date")
    rows = []
    for mode in ["tail", "open", "open_proxy"]:
        settings = replace(
            load_settings(slippage="vwap_with_impact"),
            participation=dec(0.05),
            max_participation=dec(0.05),
            average_fill_price=True,
            split_parent_orders=True,
            fee_scope="child",
            half_spread_tick_floor=dec(0.5),
            volatility_impact_coefficient=dec(0.5),
        )
        e = ScheduledLongReplay(
            sample.trade_date, settings, capital=1e8, mode=mode, horizon=5
        )
        previous = None
        for i, row in enumerate(sample.itertuples()):
            day = row.trade_date.date()
            bar = None
            if mode == "tail" and row.trade_date in tail.index:
                b = tail.loc[row.trade_date]
                bar = Bar(
                    SID,
                    SID,
                    datetime.combine(day, time(14, 55)),
                    int(b.shares),
                    float(b.amount),
                    float(b.low),
                    float(b.high),
                    bool(b.quote_valid and b.trades_valid),
                    True,
                    round(row.pre_close * 0.9, 2),
                    round(row.pre_close * 1.1, 2),
                    not bool(row.observed_trade),
                    False,
                    float(row.sigma),
                    float(row.adv),
                )
            elif mode == "open_proxy":
                # Past-only capacity scenario, NOT measured auction matched size.
                volume = max(1, int(row.volume_est))
                bar = Bar(
                    SID,
                    SID,
                    datetime.combine(day, time(9, 25)),
                    volume,
                    float(row.open) * volume,
                    float(row.open),
                    float(row.open),
                    True,
                    True,
                    round(row.pre_close * 0.9, 2),
                    round(row.pre_close * 1.1, 2),
                    not bool(row.observed_trade),
                    False,
                    float(row.sigma),
                    float(row.adv),
                )
            state_asof = (
                datetime.combine(previous.trade_date.date(), time(15))
                if previous is not None
                else datetime.combine(day, time(9))
            )
            q = SessionQuote(
                float(row.open),
                float(row.close),
                bar,
                (
                    "tail"
                    if mode == "tail"
                    else "auction" if mode == "open" else "open_proxy"
                ),
                state_asof,
                no_buy=bool(previous.is_st) if previous is not None else False,
            )
            s = (
                None
                if i == 0
                else Signal(i - 1, {SID: 0.99}, {SID: float(previous.close)})
            )
            e.step(i, {SID: q}, s)
            previous = row
        folder = P / mode
        folder.mkdir(exist_ok=True)
        for name, frame in [
            ("nav", e.bridges),
            ("sleeves", e.sleeves),
            ("positions", e.positions),
            ("fills", e.fills),
            ("orders", e.orders),
            ("intents", e.intents),
        ]:
            pd.DataFrame(frame).to_parquet(folder / f"{name}.parquet", index=False)
        daily = pd.DataFrame(e.bridges)
        sleeves = pd.DataFrame(e.sleeves)
        aggregate = sleeves.groupby("trade_date")[["nav", "previous_nav"]].sum()
        np.testing.assert_allclose(
            aggregate.nav.to_numpy(), daily.nav.to_numpy(), atol=1e-6, rtol=0
        )
        max_stock_error = 0.0
        if e.positions:
            pos = pd.DataFrame(e.positions)
            totals = (
                pos.groupby("trade_date")[
                    [
                        "stock_overnight_pnl",
                        "stock_before_execution_pnl",
                        "stock_execution_pnl",
                        "intraday_pnl_after_execution",
                    ]
                ]
                .sum()
                .sum(axis=1)
            )
            check = daily.set_index("trade_date").nav.diff()
            check.iloc[0] = daily.nav.iloc[0] - 1e8
            error = (totals.reindex(check.index, fill_value=0) - check).abs()
            max_stock_error = float(error.max())
            assert max_stock_error < 1e-5
        shared = (
            max(
                (
                    sum(
                        f["filled"]
                        for f in e.fills
                        if f["trade_date"] == day and f["security_id"] == SID
                    )
                    - int(0.05 * tail.loc[pd.Timestamp(day), "shares"])
                    for day in daily.trade_date.dt.date
                    if pd.Timestamp(day) in tail.index
                ),
                default=0,
            )
            if mode == "tail"
            else 0
        )
        assert shared <= 0
        rows.append(
            dict(
                mode=mode,
                sessions=len(daily),
                fills=len(e.fills),
                opening_auction_verified=False,
                production_approved=False,
                max_stock_pnl_reconciliation_error=max_stock_error,
                nav_is_sum_of_actual_sleeves=True,
                shared_capacity_excess=max(0, shared),
                first_day_holdings=sum(
                    p["shares_close"]
                    for p in e.positions
                    if p["trade_date"] == sample.trade_date.iloc[0]
                ),
                no_same_signal_day_entry=all(
                    f["trade_date"] > sample.trade_date.iloc[f["signal_session"]].date()
                    for f in e.fills
                ),
            )
        )
        print(rows[-1], flush=True)
    write_json(
        P / "audit.json",
        dict(
            cases=rows,
            holdout_accessed=False,
            production_approved=False,
            source_sha256=digest(Path(__file__)),
            engine_sha256=digest(ROOT / "src/quant_research/scheduled_long_replay.py"),
            input_sha256=inputs,
            scope="One predeclared stock, Jan2024, bookkeeping integration only. No strategy alpha/Sharpe comparison. Strict open intentionally cannot fill without auction observations.",
        ),
    )
    # Fixed illustrative dates, after the accounting check; never select by Y.
    source = sample.set_index("trade_date")
    endpoints = []
    for day in [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-10")]:
        b = tail.loc[day]
        endpoints.append(
            dict(
                date=str(day.date()),
                open=float(source.loc[day, "open"]),
                close=float(b.close),
                vwap=float(b.amount / b.shares),
            )
        )
    label = pd.read_parquet(
        P.parent / "labels/year=2024/data.parquet",
        filters=[
            ("security_id", "=", SID),
            ("trade_date", "=", pd.Timestamp("2024-01-02")),
        ],
    ).iloc[0]
    labels = {name: float(label[name + "5d"]) for name in ["open", "close", "vwap"]}
    for name in labels:
        np.testing.assert_allclose(
            labels[name],
            endpoints[1][name] / endpoints[0][name] - 1,
            atol=1e-12,
            rtol=0,
        )
    write_json(
        P.parent / "label_example.json",
        dict(
            signal="2024-01-02",
            entry=str(label.entry_date.date()),
            exit=str(label.exit5d_date.date()),
            known=str(label.label5d_known_date.date()),
            prices=endpoints,
            labels=labels,
            no_corporate_action_in_example_window=True,
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()
