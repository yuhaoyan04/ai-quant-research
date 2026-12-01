"""Hold portfolio targets fixed and compare opening, VWAP and multi-day execution."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT, STOCKS
from research_csi1000_optimizer import prepare_day, price_limit_fraction, trade
from study_strategy_families import EARLY, RECENT, summarize
from sweep_index_enhancement import benchmark


MINUTE = STOCKS / "intraday_5m_qfq_code_changes_v1"
MODES = {"open": 1, "open_retry5": 5, "open_staged3": 3, "day_vwap": 1, "tail_vwap": 1}


def market_data(weights):
    start = int(weights["trade_date"].min()[:4])
    last = int(weights["trade_date"].max()[:4])
    ids = sorted(weights["security_id"].unique())
    weights_by_year = {}
    for year in range(start, last + 1):
        date = weights.loc[weights["trade_date"].str.startswith(str(year)), "trade_date"].unique()
        weights_by_year[year] = [pd.Timestamp(d) for d in date]
    tail = pd.read_parquet(MINUTE / "accepted_endpoints.parquet",
                          columns=["instrument_id", "trade_date", "tail_vwap", "tail_vwap_price_conflict"],
                          filters=[("trade_date", "in", sum(weights_by_year.values(), []))])
    tail = tail.loc[~tail["tail_vwap_price_conflict"] & tail["tail_vwap"].gt(0)].drop(columns="tail_vwap_price_conflict")
    tail["trade_date"] = tail["trade_date"].astype(str)
    pieces = []
    for year in range(start - 1, last + 1):
        path = f"daily/year={year}/data.parquet"
        q = pd.read_parquet(STOCKS / "daily_qfq_amount_verified_v1" / path,
            columns=["trade_date", "security_id", "instrument_id", "open", "close", "high", "low", "pre_close",
                     "observed_trade", "qfq_status", "qfq_return_1d", "is_st", "trade_status", "amount", "vwap_est"],
            filters=[("canonical_security_day", "=", True), ("security_id", "in", ids)])
        q["trade_date"] = q["trade_date"].astype(str)
        if year in weights_by_year:
            scale = pd.read_parquet(STOCKS / "minute_qfq_amount_verified_v1" / path,
                columns=["trade_date", "instrument_id", "qfq_multiplier"],
                filters=[("trade_date", "in", weights_by_year[year])])
            scale["trade_date"] = scale["trade_date"].astype(str)
            chosen = tail.merge(scale, on=["trade_date", "instrument_id"], validate="one_to_one")
            chosen["tail"] = chosen["tail_vwap"] / chosen["qfq_multiplier"]
            q = q.merge(chosen[["trade_date", "instrument_id", "tail"]], on=["trade_date", "instrument_id"],
                        how="left", validate="one_to_one")
        pieces.append(q)
    quotes = pd.concat(pieces, ignore_index=True).sort_values(["security_id", "trade_date"])
    rolling = quotes.groupby("security_id", sort=False)["amount"].rolling(20, min_periods=5).mean()
    quotes["prior_adv"] = rolling.droplevel(0).groupby(quotes["security_id"]).shift()
    return dict(iter(quotes.groupby("trade_date", sort=True)))


def price_split(q, asset_index, gross, variant):
    date = q["trade_date"].iat[0]
    q = q.set_index("security_id").reindex(asset_index)
    px = q["tail"] if variant == "tail_vwap" else q["vwap_est"]
    low = q["low"].to_numpy()
    high = q["high"].to_numpy()
    ref = q["pre_close"].to_numpy(dtype=float)
    valid = (px.gt(0) & px.ge(low - .01) & px.le(high + .01) & q["observed_trade"].eq(True)
             & q["qfq_status"].eq("linked") & q["close"].gt(0) & q["pre_close"].gt(0)).to_numpy(dtype=bool, na_value=False)
    limit = price_limit_fraction(q, date)
    upper = np.floor(ref * (1 + limit) * 100 + .5 + 1e-9) / 100
    lower = np.floor(ref * (1 - limit) * 100 + .5 + 1e-9) / 100
    price = px.to_numpy(dtype=float, na_value=np.nan)
    intra = np.divide(q["close"].to_numpy(dtype=float), price, out=np.ones(len(q)), where=valid)
    # For the tail auction proxy, require the endpoint itself to permit the order side.
    buy_level = price if variant == "tail_vwap" else low
    sell_level = price if variant == "tail_vwap" else high
    return gross / intra, intra, valid & (buy_level < upper - 1e-8), valid & (sell_level > lower + 1e-8), valid


def replay(weights, market, official, variant, bp):
    instruments = pd.Index(sorted(weights["security_id"].unique()))
    targets = {d: part.pivot(index="security_id", columns="strategy", values="target_weight").reindex(instruments).fillna(0)
               for d, part in weights.groupby("trade_date")}
    names = sorted(weights["strategy"].unique())
    holding = {s: np.zeros(len(instruments)) for s in names}
    cash = dict.fromkeys(names, 1e8)
    goal = {}
    countdown = dict.fromkeys(names, 0)
    fee = bp / 10000
    records = []
    for day, rows in market.items():
        if day < min(targets) or day not in official.index or pd.isna(official.at[day]):
            continue
        gross, before, after, buy, sell, missing = prepare_day(rows, instruments)
        today = targets.get(day)
        if today is not None:
            for name in today.columns:
                countdown[name] = MODES[variant]
        capacity = rows.set_index("security_id").reindex(instruments)["prior_adv"].fillna(0).to_numpy() * .05
        valid_quote = None
        if any(countdown.values()) and variant.endswith("vwap"):
            before, after, buy, sell, valid_quote = price_split(rows, instruments, gross, variant)
            if variant == "tail_vwap":
                capacity *= .10
        for strategy in names:
            old = holding[strategy]
            nav = old.sum() + cash[strategy]
            turn, cost, desired_notional, missing_execution_notional = 0., 0., 0., 0.
            if countdown[strategy]:
                now = old * before
                open_nav = now.sum() + cash[strategy]
                if today is not None and strategy in today:
                    goal[strategy] = today[strategy].to_numpy() * open_nav
                else:
                    goal[strategy] = goal[strategy] * before
                gap = goal[strategy] - now
                planned = gap / countdown[strategy] if variant == "open_staged3" else gap
                desired_notional = np.abs(planned).sum() / open_nav
                if valid_quote is not None:
                    missing_execution_notional = np.abs(planned[~valid_quote]).sum() / open_nav
                target = (now + planned) / open_nav
                funded, cash[strategy], cost, turn = trade(now, cash[strategy], target, buy, sell, capacity, fee)
                holding[strategy] = funded * after
                goal[strategy] = goal[strategy] * after
                countdown[strategy] -= 1
            else:
                holding[strategy] = old * gross
            new = holding[strategy].sum() + cash[strategy]
            records.append((day, strategy, new / nav - 1, new, turn, cost / nav, old[missing].sum() / nav,
                            official.at[day], desired_notional, missing_execution_notional))
    return pd.DataFrame(records, columns=["trade_date", "strategy", "net_return", "nav", "turnover_one_way",
        "cost_fraction", "missing_weight", "official_return", "planned_notional_fraction", "missing_fill_quote_fraction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--strategies", nargs="+", help="Freeze these enhanced strategies alongside the two controls")
    parser.add_argument("--research-2024", action="store_true", help="Report only the 2020–2024 research period")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, _, _, official = benchmark("000852")
    selected = args.strategies or [json.loads((args.study / "selection.json").read_text())["selected_on_2021"]]
    weights = pd.read_parquet(args.study / "cost-10/weights.parquet", filters=[("strategy", "in", ["B0", "F1", *selected])])
    if args.research_2024 and weights["trade_date"].max() > "2024-12-31":
        raise ValueError("Requested research period crosses the end of 2024")
    windows = [("history_2022_2024", ("2022-01-01", "2024-12-31")), ("2024", ("2024-01-01", "2024-12-31"))] if args.research_2024 else [
        ("test_early", EARLY), ("test_recent", RECENT)]
    market = market_data(weights)
    daily, reports = [], []
    for bp in (10, 20):
        for variant in MODES:
            r = replay(weights, market, official, variant, bp)
            daily.append(r.assign(variant=variant, cost_bp=bp))
            for window, limits in windows:
                m = summarize(r, "H00852", *limits, window)
                reports.append(m.assign(variant=variant, cost_bp=bp))
            print(variant, bp, flush=True)
    pd.concat(daily, ignore_index=True).to_csv(args.output / "daily.csv", index=False)
    pd.concat(reports, ignore_index=True).to_csv(args.output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
