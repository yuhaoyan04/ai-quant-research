"""Replay the fixed close1d scores at the archived 14:55 quote with fees only."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.intraday_backtest import AccountMark, ZERO, child_size, dec, load_settings, money, nav_metrics
from quant_research.listing_status import DELISTED_VALUATIONS, mark_delisted_positions, read_listing_notices, restrictions_at
from run_close1d_research_replay import MARKET, OUTPUT as STRICT, good_price, plot_curves, proxy_action, select_portfolio
from stage_close1d_research_replay import DATA, MINUTES, load_json, write_frame
from build_minute_qfq import save_json


OUTPUT = DATA / "a_share_close1d_quote_baseline_v1"
START, END = date(2020, 1, 2), date(2024, 12, 31)
CONTEXT = {}


def quote_panel():
    manifest = load_json(MINUTES / "manifest.json")
    bounds = [("trade_date", ">=", pd.Timestamp(START)), ("trade_date", "<=", pd.Timestamp(END))]
    keys = ["instrument_id", "trade_date"]
    quotes = pd.read_parquet(MINUTES / manifest["security_days"], columns=[*keys, "preclose1455"], filters=bounds)
    scale_root = DATA / "minute_qfq_amount_verified_v1"
    scale = pd.concat([pd.read_parquet(scale_root / f"daily/year={year}/data.parquet", columns=[*keys, "qfq_multiplier"])
                       for year in range(START.year, END.year + 1)], ignore_index=True)
    if not scale.trade_date.between(str(START), str(END)).all():
        raise ValueError("Quote scale outside research")
    joined = quotes.merge(scale, on=keys, how="left", validate="one_to_one")
    if joined.qfq_multiplier.isna().any() or joined.qfq_multiplier.le(0).any():
        raise ValueError("Every archived quote requires its raw-price scale")
    joined["quote"] = (joined.preclose1455 / joined.qfq_multiplier).round(2)
    return joined[[*keys, "quote"]]


def order_plan(day, capital, selected, book, quotes, cash, fees):
    """Same quote for sizing and fills. Integer lots and fee reserve apply to the whole target."""
    balance = cash
    orders = []
    for sid, row in quotes.items():
        price = dec(row.quote)
        held = book.get(sid, 0)
        desired = child_size(row.instrument_id, "buy", int(capital / 100 / price), 0) if sid in selected else 0
        diff = desired - held
        direction = "buy" if diff > 0 else "sell"
        size = child_size(row.instrument_id, direction, abs(diff), held)
        if not size:
            continue
        value = size * price
        fee = fees.quote(day, row.instrument_id, direction, value).total
        balance += (-value if direction == "buy" else value) - fee
        orders.append((sid, row, direction, size, price, value, fee))
    return balance, orders


def affordable_plan(day, capital, selected, book, quotes, cash, fees):
    def plan(base):
        return order_plan(day, base, selected, book, quotes, cash, fees)

    balance, orders = plan(capital)
    if balance >= 0:
        return balance, orders, False
    lower, upper = 0, int(capital * 100) - 1
    best = plan(ZERO)
    if best[0] < 0:
        raise ValueError("Insufficient available cash even after proposed liquidations")
    while lower <= upper:
        mid = (lower + upper) // 2
        candidate = plan(Decimal(mid).scaleb(-2))
        if candidate[0] >= 0:
            best = candidate
            lower = mid + 1
        else:
            upper = mid - 1
    return *best, True


def run_one(strategy):
    market, sessions = CONTEXT["market"], CONTEXT["sessions"]
    targets = CONTEXT["targets"][strategy]
    valuation = CONTEXT.get("delisted_valuation", "carry_last")
    settings = load_settings(fee_mode="historical", slippage="vwap_only")
    cash = settings.initial_cash
    previous, positions, marks, basis = {}, {}, {}, {}
    results, daily, fills, inventory = [], [], [], []
    stats = Counter()
    for day in sessions:
        current = market[day]
        status = CONTEXT["restrictions"][day]
        opening_cash = cash
        for sid, shares in tuple(positions.items()):
            if sid in status.closed:
                continue
            row = current.get(sid)
            if row is None or sid not in basis or not good_price(row.pre_close):
                continue
            action = proxy_action(day, sid, shares, basis[sid], dec(row.pre_close))
            if action:
                cash += action.cash
                positions[sid] += action.shares_delta
                if not positions[sid]:
                    del positions[sid]
                marks[sid] = dec(row.pre_close)
        proxy_cash = cash - opening_cash
        day_fees, traded, selected = ZERO, ZERO, set()
        priced = {}
        restricted_exit = (positions.keys() & status.no_buy) - status.closed
        if day in targets or restricted_exit:
            if day in targets:
                signal, ordered = targets[day]
                if signal >= day:
                    raise ValueError("Signals must precede the simulation window")
                selected = set(select_portfolio(ordered, current, previous, 100, status.no_buy))
                relevant = (selected | positions.keys()) - status.closed
            else:
                signal, relevant = previous_day, restricted_exit
            priced = {sid: r for sid in sorted(relevant) if (r := current.get(sid)) is not None and good_price(r.quote)}
            known_quote_value = sum((positions[sid] * dec(r.quote) for sid, r in priced.items() if sid in positions), ZERO)
            # Unpriced holdings remain in place and cannot finance new purchases.
            capital = cash + known_quote_value
            cash, orders, reserve = affordable_plan(day, capital, selected, positions, priced, cash, settings.fees)
            stats["cash_reserve_days"] += int(reserve)
            stats["missing_target_quotes"] += len(selected - priced.keys())
            stats["missing_exit_quotes"] += len(positions.keys() - selected - priced.keys())
            for sid, row, direction, shares, price, value, fee in orders:
                if sid in status.closed or direction == "buy" and sid in status.no_buy:
                    raise ValueError("Listing restriction breached")
                sign = 1 if direction == "buy" else -1
                positions[sid] = positions.get(sid, 0) + sign * shares
                if positions[sid] < 0:
                    raise ValueError("Negative inventory")
                if not positions[sid]:
                    del positions[sid]
                day_fees += fee
                traded += value
                fills.append({"trade_date": day, "signal_date": signal, "security_id": sid,
                              "instrument_id": row.instrument_id, "side": direction, "shares": shares,
                              "price": float(price), "amount": float(value), "fees": float(fee),
                              "zero_volume_quote": row.shares == 0})
            fees_flow = sum(((-value if side == "buy" else value) - fee for _, _, side, _, _, value, fee in orders), ZERO)
            if cash < 0 or cash != opening_cash + proxy_cash + fees_flow:
                raise ValueError("Cash failed to reconcile")
        stale = []
        next_basis = {}
        target_value = ZERO
        for sid, qty in positions.items():
            row = current.get(sid)
            if sid in status.closed:
                stale.append(sid)
            elif row is not None and row.observed_trade and good_price(row.close):
                marks[sid] = dec(row.close)
                next_basis[sid] = marks[sid]
            elif row is not None and good_price(row.pre_close):
                marks[sid] = dec(row.pre_close)
                next_basis[sid] = marks[sid]
            else:
                stale.append(sid)
                if sid in basis:
                    next_basis[sid] = basis[sid]
            if sid in selected:
                target_value += qty * marks[sid]
            closed = sid in status.closed
            price = ZERO if closed and valuation == "zero" else marks[sid]
            inventory.append({"trade_date": day, "security_id": sid, "shares": qty,
                              "price": float(price), "last_market_mark": float(marks[sid]),
                              "market_value": float(qty * price), "delisted": closed, "in_target": sid in selected})
        value = money(sum((q * marks[sid] for sid, q in positions.items()), ZERO))
        closed_holds = positions.keys() & status.closed
        last_price_mark = AccountMark(day, money(cash + value), cash, value, tuple(stale))
        mark, closed_value = mark_delisted_positions(last_price_mark, positions, marks, status, valuation)
        adjustment = last_price_mark.nav - mark.nav
        nav = mark.nav
        if nav <= 0 or nav != mark.cash + mark.market_value:
            raise ValueError(f"Invalid marked account on {day}")
        results.append(mark)
        daily.append({"trade_date": day, "strategy": strategy, "nav": float(nav), "cash": float(cash),
                      "market_value": float(mark.market_value), "fees": float(day_fees), "turnover_notional": float(traded),
                      "target_weight": None if not selected else float(target_value / nav), "cash_proxy": float(proxy_cash),
                      "delisted_value": float(closed_value - adjustment), "delisted_positions": len(closed_holds),
                      "delisted_last_market_value": float(closed_value), "delisting_write_down": float(adjustment),
                      "stale_value": float(sum((positions[sid] * marks[sid] for sid in stale), ZERO) - adjustment)})
        previous, basis, previous_day = current, next_basis, day

    destination = CONTEXT["output"] / strategy
    destination.mkdir(exist_ok=True)
    frames = {"nav": pd.DataFrame(daily), "fills": pd.DataFrame(fills), "positions": pd.DataFrame(inventory)}
    for name, frame in frames.items():
        write_frame(destination / f"{name}.parquet", frame)
    fills = frames["fills"]
    f = frames["nav"]
    metrics = nav_metrics(results, sessions[0], settings.initial_cash, periods=settings.annualization,
                          risk_free=settings.annual_risk_free_rate)
    metrics.update(strategy=strategy, end_nav=results[-1].nav.__float__(), fees_paid=float(f.fees.sum()),
                   mean_target_weight=float(f.target_weight.mean()), mean_cash_weight=float((f.cash / f.nav).mean()),
                   trade_fills=len(fills), zero_volume_quote_fills=int(fills.zero_volume_quote.sum()),
                   terminal_delisted_positions=int(f.delisted_positions.iloc[-1]),
                   terminal_delisted_value=float(f.delisted_value.iloc[-1]),
                   terminal_delisting_write_down=float(f.delisting_write_down.iloc[-1]),
                   terminal_stale_weight=float(f.stale_value.iloc[-1] / f.nav.iloc[-1]), **stats)
    print(strategy, metrics, flush=True)
    return metrics


def main(output: Path = OUTPUT, events: Path | None = None, strategy: str | None = None, source: Path = MARKET,
         delisted_valuation: str | None = None, strict_comparison: Path | None = STRICT):
    marks = load_json(source / "manifest.json")
    valuation = delisted_valuation or ("zero" if "listing_notices_sha256" in marks else "carry_last")
    if (marks["holdout_accessed"] or (marks["first_session"], marks["last_session"]) != (str(START), str(END))
            or strict_comparison is not None and load_json(strict_comparison / "manifest.json")["holdout_accessed"]):
        raise ValueError("Expected a sealed research range")
    for filename, digest in marks["files"].items():
        if sha256_file(source / filename) != digest:
            raise ValueError(f"Changed staged replay input: {filename}")
    with exclusive_lock(output / ".replay.lock"):
        if (output / "manifest.json").exists():
            raise FileExistsError(output)
        daily, ranks = [pd.read_parquet(source / f) for f in ("market.parquet", "targets.parquet")]
        daily = daily.merge(quote_panel(), on=["instrument_id", "trade_date"], how="left", validate="one_to_one")
        for f in (daily, ranks):
            f["trade_date"] = f.trade_date.dt.date
            if not f.trade_date.between(START, END).all():
                raise ValueError("Unexpected research dates")
        ranks["signal_date"] = ranks.signal_date.dt.date
        sessions = [date.fromisoformat(s) for s in marks["sessions"]]
        targets = {name: {d: (g.signal_date.iloc[0], tuple(g.security_id)) for d, g in block.groupby("trade_date", sort=False)}
                   for name, block in ranks.groupby("strategy", sort=False)}
        expected = set(marks.get("strategies", targets))
        if (not expected or set(targets) != expected or ("strategies" not in marks and len(targets) != 12)
                or any(set(v) != set(sessions[1:-2]) for v in targets.values())):
            raise ValueError("Unexpected target schedule")
        market = {d: dict(zip(g.security_id, g.itertuples(index=False), strict=True)) for d, g in daily.groupby("trade_date", sort=False)}
        del daily, ranks
        notices = read_listing_notices(events, END)
        listing_digest = sha256_file(events) if events else None
        if ("listing_notices_sha256" in marks and listing_digest != marks["listing_notices_sha256"]
                or valuation == "zero" and events is None):
            raise ValueError("Delisted valuation and screened scores require their listing notices")
        restrictions = {day: restrictions_at(notices, day) for day in sessions}
        CONTEXT.update(market=market, targets=targets, sessions=sessions, output=output, restrictions=restrictions,
                       delisted_valuation=valuation)
        chosen = [strategy] if strategy else list(targets)
        with ProcessPoolExecutor(max_workers=8, mp_context=get_context("fork")) as pool:
            results = pd.DataFrame(list(pool.map(run_one, chosen))).sort_values("sharpe", ascending=False)
        summary = results
        if strict_comparison is not None:
            old = pd.read_csv(strict_comparison / "summary.csv",
                              usecols=["strategy", "sharpe", "calmar", "cagr", "max_drawdown"])
            summary = results.merge(old.add_prefix("strict_").rename(columns={"strict_strategy": "strategy"}),
                                    on="strategy", how="left", validate="one_to_one")
        summary.to_csv(output / "summary.csv", index=False)
        curves = pd.concat([pd.read_parquet(output / s / "nav.parquet") for s in chosen], ignore_index=True)
        curves["trade_date"] = pd.to_datetime(curves.trade_date)
        write_frame(output / "nav_curves.parquet", curves)
        plot_curves(curves, results, output / "nav_curves.png")
        save_json(output / "manifest.json", {"holdout_accessed": False, "first": str(START), "last": str(END),
                                             "strategy_count": len(summary), "mark_count": len(sessions),
                                             "selected_signal_days": len(sessions[1:-2]),
                                             "fee_only": True, "sizing_and_fill_price": "raw_1455_quote",
                                             "unverified_zero_volume_quotes_hypothetically_filled": True,
                                             "listing_notices_sha256": listing_digest,
                                             "delisted_valuation": valuation,
                                             "replay_market_sha256": sha256_file(source / "manifest.json"),
                                             "files": {str(p.relative_to(output)): sha256_file(p) for p in output.rglob("*")
                                                       if p.suffix in {".csv", ".parquet", ".png"}}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=MARKET)
    parser.add_argument("--listing-notices", type=Path)
    parser.add_argument("--strategy")
    parser.add_argument("--delisted-valuation", choices=DELISTED_VALUATIONS)
    parser.add_argument("--strict-comparison", type=Path)
    options = parser.parse_args()
    comparison = options.strict_comparison or (STRICT if options.source == MARKET else None)
    main(options.output, options.listing_notices, options.strategy, options.source, options.delisted_valuation,
         comparison)
