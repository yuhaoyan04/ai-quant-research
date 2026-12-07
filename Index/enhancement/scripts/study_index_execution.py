"""Hold portfolio targets fixed and compare opening, VWAP and multi-day execution."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.decision_ledger import weekly_input_proof
from index_build.execution_costs import CostModel, cost_aware_scale, execute_funded, reserve_auction_buys
from index_build.governance import AdmissionError, require_archive_coverage, utc
from index_build.weekly_enhancement import WEEKLY
from audit_execution_costs import REFERENCES as MATCHED_CONTROLS
from build_factor_risk import PROJECT, STOCKS
from research_csi1000_optimizer import prepare_day, price_limit_fraction, trade
from study_strategy_families import EARLY, RECENT, summarize
from summarize_enhancement_studies import block_indices
from sweep_index_enhancement import PANEL, benchmark


MINUTE = STOCKS / "intraday_5m_qfq_code_changes_v1"
MODES = {"open": 1, "open_retry5": 5, "open_staged3": 3, "day_vwap": 1, "tail_vwap": 1}
OVERLAY_PENALTY_BP = 3.
COMPARISON_ARMS = ("prior_close_full_tilt", "prior_close_cost_aware")
FILL_DIAGNOSTICS = ("desired_cny", "missing_input_cny", "direction_blocked_cny",
                    "capacity_blocked_cny", "cash_blocked_cny", "filled_cny")
INSTITUTIONAL_CAPITAL_CNY = 1e9
AUCTION_PARTICIPATION = .05


def market_data(weights, *, opening_only=False, audited_history=None, calendar=None):
    start = int(weights["trade_date"].min()[:4])
    last = int(weights["trade_date"].max()[:4])
    ids = sorted(weights["security_id"].unique())
    weights_by_year = {}
    if not opening_only:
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
        cols = ["trade_date", "security_id", "instrument_id", "open", "close", "high", "low", "pre_close",
                "observed_trade", "qfq_status", "qfq_return_1d", "is_st", "trade_status", "amount"]
        filters = [("canonical_security_day", "=", True), ("security_id", "in", ids)]
        if audited_history is not None:
            first = pd.Timestamp(year=year, month=1, day=1)
            last_date = min(pd.Timestamp(year=year + 1, month=1, day=1), pd.Timestamp("2025-01-01"))
            q = pd.read_parquet(audited_history, columns=cols,
                                filters=[*filters, ("trade_date", ">=", first), ("trade_date", "<", last_date)])
        else:
            q = pd.read_parquet(STOCKS / "daily_qfq_amount_verified_v1" / path,
                                columns=[*cols, "vwap_est"], filters=filters)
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
    if audited_history is not None:
        dates = calendar[(calendar >= f"{start - 1}-01-01") & (calendar <= "2024-12-31")]
        keyed = quotes.set_index(["trade_date", "security_id"], verify_integrity=True)
        amount = keyed.amount.unstack().reindex(dates)
        returns = keyed.qfq_return_1d.where(keyed.qfq_status.eq("linked")).unstack().reindex(dates)
        quotes["prior_adv"] = amount.rolling(20, min_periods=5).mean().shift().stack().reindex(keyed.index).to_numpy()
        quotes["prior_volatility"] = returns.rolling(20, min_periods=5).std().shift().stack().reindex(keyed.index).to_numpy()
        return dict(iter(quotes.groupby("trade_date", sort=True)))
    rolling = quotes.groupby("security_id", sort=False)["amount"].rolling(20, min_periods=5).mean()
    quotes["prior_adv"] = rolling.droplevel(0).groupby(quotes["security_id"]).shift()
    if opening_only:
        returns = quotes["qfq_return_1d"].where(quotes["qfq_status"].eq("linked"))
        rolling = returns.groupby(quotes["security_id"], sort=False).rolling(20, min_periods=5).std()
        quotes["prior_volatility"] = rolling.droplevel(0).groupby(quotes["security_id"]).shift()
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


def read_auction_volume(path):
    """Matched opening-auction shares from an independent exchange data source."""
    auction = pd.read_parquet(path, columns=["trade_date", "security_id", "auction_volume_shares"],
                              filters=[("trade_date", ">=", "2020-01-01"), ("trade_date", "<=", "2024-12-31")])
    dates = pd.to_datetime(auction.trade_date, format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    shares = auction["auction_volume_shares"]
    if (auction.empty or not dates.eq(auction.trade_date).all() or auction["security_id"].isna().any()
            or not np.isfinite(shares).all() or shares.lt(0).any() or shares.mod(1).ne(0).any()):
        raise ValueError("Opening-auction data requires dates, security IDs and nonnegative integer shares")
    return {day: rows.set_index("security_id", verify_integrity=True)["auction_volume_shares"]
            for day, rows in auction.groupby("trade_date")}


def replay(weights, market, official, variant, bp, *, cost_model=None, prior_close_sizing=False,
           overlay_penalty_bp=None, capital_cny=None, auction_volume=None, target_builder=None,
           delisting_zero_marks=None, account_observer=None):
    if (prior_close_sizing and (cost_model is None or variant != "open")
            or overlay_penalty_bp is not None and not prior_close_sizing):
        raise ValueError("The cost-aware comparison requires prior-close orders and funded opening execution")
    if target_builder is not None and (not prior_close_sizing or auction_volume is not None):
        raise ValueError("Dynamic research targets require the prior-close sizing model")
    if delisting_zero_marks is not None and (not prior_close_sizing or auction_volume is not None):
        raise ValueError("Conservative delisting marks are a conditional research valuation policy")
    instruments = pd.Index(sorted(weights["security_id"].unique()))
    targets = {d: part.pivot(index="security_id", columns="strategy", values="target_weight").reindex(instruments).fillna(0)
               for d, part in weights.groupby("trade_date")}
    names = sorted(weights["strategy"].unique())
    holding = {s: np.zeros(len(instruments)) for s in names}
    if auction_volume is not None and (not prior_close_sizing or cost_model is None or variant != "open"
                                       or overlay_penalty_bp is not None):
        raise ValueError("Auction matching requires presized orders and funded opening execution")
    capital = WEEKLY.capital_cny if capital_cny is None else capital_cny
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Initial capital must be positive and finite")
    cash = dict.fromkeys(names, capital)
    goal = {}
    countdown = dict.fromkeys(names, 0)
    fee = bp / 10000
    records = []
    component_records = []
    write_down_records = []
    start = min(targets)
    days = market
    if cost_model is not None:
        if variant.endswith("vwap"):
            raise ValueError("Component execution currently supports opening orders")
        reference = official.loc[official.index >= start]
        if (reference.empty or reference.isna().any() or not reference.index.is_monotonic_increasing
                or reference.index.has_duplicates or set(reference.index).difference(market)
                or set(targets).difference(reference.index)):
            raise ValueError("Incomplete session coverage for component execution")
        days = reference.index
    for day in days:
        if day < start or day not in official.index or pd.isna(official.at[day]):
            continue
        rows = market[day]
        gross, before, after, buy, sell, missing = prepare_day(rows, instruments)
        written_off = np.zeros(len(instruments), dtype=bool)
        if delisting_zero_marks is not None:
            written_off = np.array([day >= delisting_zero_marks.get(s, '9999-12-31') for s in instruments])
            # Zero is a conservative valuation, never a fill or cash settlement.
            gross[written_off] = 0.
            missing[written_off] = False
            buy[written_off] = sell[written_off] = False
        today = targets.get(day)
        if today is not None:
            for name in today.columns:
                countdown[name] = MODES[variant]
        market_rows = rows.set_index("security_id").reindex(instruments)
        adv = market_rows["prior_adv"].fillna(0).to_numpy()
        capacity = adv * (WEEKLY.prior_adv_fraction if cost_model is not None else .05)
        valid_quote = None
        if cost_model is not None:
            daily_volatility = market_rows["prior_volatility"].to_numpy()
            valid_quote = (adv > 0) & np.isfinite(daily_volatility) & (daily_volatility >= 0)
        if prior_close_sizing:
            opening = market_rows["open"].to_numpy(dtype=float)
            prior_reference = market_rows["pre_close"].to_numpy(dtype=float)
            usable_open = np.isfinite(opening) & np.isfinite(prior_reference) & (opening > 0) & (prior_reference > 0)
            before = np.divide(opening, prior_reference, out=np.ones(len(instruments)), where=usable_open)
            after = gross / before
            capacity = np.where(usable_open, capacity, np.nan)
            valid_quote &= usable_open
        if auction_volume is not None:
            close = market_rows["close"].to_numpy(dtype=float)
            linked = market_rows["qfq_status"].eq("linked").to_numpy() & ~missing
            observed = market_rows["observed_trade"].eq(True).to_numpy()
            valid_split = linked & observed & usable_open & np.isfinite(close) & (close > 0)
            calculated = np.divide(close, prior_reference, out=np.ones(len(instruments)), where=valid_split)
            missing |= linked & (~valid_split | ~np.isclose(gross, calculated, rtol=2e-7, atol=1e-8))
            quoted = valid_split & ~missing
            before = np.divide(opening, prior_reference, out=np.ones(len(instruments)), where=quoted)
            after = np.divide(close, opening, out=np.ones(len(instruments)), where=quoted)
            gross = before * after
            bands = price_limit_fraction(market_rows, day)
            upper = np.floor(prior_reference * (1 + bands) * 100 + .5 + 1e-9) / 100
            worst_price_ratio = np.divide(upper, prior_reference, out=np.full(len(instruments), np.nan),
                                          where=np.isfinite(prior_reference) & (prior_reference > 0))
            auction_shares = auction_volume.get(day, pd.Series(dtype=float)).reindex(instruments).to_numpy(dtype=float)
            valid_quote &= quoted & np.isfinite(auction_shares) & (auction_shares >= 0)
            if (valid_quote & ~market_rows["instrument_id"].fillna("").str.startswith(("sh.", "sz.")).to_numpy()).any():
                raise ValueError("Auction execution fee model covers Shanghai and Shenzhen A shares")
            capacity = np.where(valid_quote, np.minimum(capacity, AUCTION_PARTICIPATION * auction_shares * opening), np.nan)
        if any(countdown.values()) and variant.endswith("vwap"):
            before, after, buy, sell, valid_quote = price_split(rows, instruments, gross, variant)
            if variant == "tail_vwap":
                capacity *= .10
        if written_off.any():
            before[written_off], after[written_off] = 0., 1.
            capacity[written_off] = 0.
        for strategy in names:
            old = holding[strategy]
            if delisting_zero_marks is not None:
                write_down_records.append(float(old[written_off].sum()))
            nav = old.sum() + cash[strategy]
            turn, cost, desired_notional, missing_execution_notional = 0., 0., 0., 0.
            components = np.zeros(5)
            bought, sold = 0., 0.
            scale, savings_bp = np.nan, 0.
            reserved_buy_fraction = 1.
            diagnostics = dict.fromkeys(FILL_DIAGNOSTICS, 0.)
            now = old * before
            funded = now
            if cost_model is not None and (old[missing] > 0).any():
                unresolved = instruments[missing & (old > 0)].tolist()
                raise ValueError(f"Unverified mark for held positions {unresolved} in {strategy} on {day}")
            if countdown[strategy]:
                open_nav = now.sum() + cash[strategy]
                if prior_close_sizing:
                    target = (today[strategy].to_numpy() if target_builder is None else
                              np.asarray(target_builder(day, strategy, old.copy(), cash[strategy], instruments), dtype=float))
                    if (target.shape != (len(instruments),) or not np.isfinite(target).all()
                            or (target < 0).any() or abs(target.sum()-1) > 1e-8):
                        raise ValueError(f"Invalid dynamic target for {strategy} on {day}")
                    if overlay_penalty_bp is not None and strategy == WEEKLY.primary_strategy:
                        passive = today[WEEKLY.passive_control].to_numpy()
                        scale, savings_bp = cost_aware_scale(
                            passive, target, old, cash[strategy], adv, daily_volatility,
                            day=day, model=cost_model, target_penalty_bp=overlay_penalty_bp)
                        target = passive + scale * (target - passive)
                    reference_order = target * nav - old
                    planned = reference_order * before
                    if auction_volume is not None:
                        reserved_buy_fraction = reserve_auction_buys(
                            reference_order.clip(min=0) * worst_price_ratio, cash[strategy], adv, daily_volatility,
                            day=day, model=cost_model)
                elif today is not None and strategy in today:
                    goal[strategy] = today[strategy].to_numpy() * open_nav
                else:
                    goal[strategy] = goal[strategy] * before
                if not prior_close_sizing:
                    gap = goal[strategy] - now
                    planned = gap / countdown[strategy] if variant == "open_staged3" else gap
                desired_notional = np.abs(planned).sum() / open_nav
                if (auction_volume is not None
                        and ((np.abs(planned) > 1e-8) & (auction_shares > 0) & missing).any()):
                    raise ValueError(f"An auction order on {day} has no verified valuation split")
                if valid_quote is not None:
                    missing_execution_notional = np.abs(planned[~valid_quote]).sum() / open_nav
                target = (now + planned) / open_nav
                if cost_model is None:
                    funded, cash[strategy], cost, turn = trade(now, cash[strategy], target, buy, sell, capacity, fee)
                else:
                    funded, cash[strategy], buy_fill, sell_fill, components = execute_funded(
                        now, cash[strategy], target.clip(min=0), buy, sell, capacity, adv, daily_volatility,
                        day=day, model=cost_model, diagnostics=diagnostics,
                        reuse_sale_proceeds=auction_volume is None, reserved_buy_fraction=reserved_buy_fraction)
                    if (funded[missing] > 1e-8).any():
                        raise ValueError(f"Unverified closing mark for a filled position in {strategy} on {day}")
                    bought, sold = buy_fill.sum(), sell_fill.sum()
                    cost = components.sum()
                    turn = (bought + sold) / (2 * open_nav)
                holding[strategy] = funded * after
                if not prior_close_sizing:
                    goal[strategy] = goal[strategy] * after
                countdown[strategy] -= 1
            else:
                holding[strategy] = old * gross
            new = holding[strategy].sum() + cash[strategy]
            records.append((day, strategy, new / nav - 1, new, turn, cost / nav, old[missing].sum() / nav,
                            official.at[day], desired_notional, missing_execution_notional))
            if cost_model is not None:
                overnight_pnl = (now - old).sum()
                intraday_pnl = (funded * (after - 1)).sum()
                if not np.isclose(new - nav, overnight_pnl + intraday_pnl - cost, rtol=1e-9, atol=1e-5):
                    raise RuntimeError(f"Daily P&L does not reconcile for {strategy} on {day}")
                component_records.append((*components, bought, sold, cash[strategy], scale, savings_bp,
                                          overnight_pnl, intraday_pnl, reserved_buy_fraction,
                                          *(diagnostics[k] for k in FILL_DIAGNOSTICS)))
            if account_observer is not None:
                stock_pnl = (now-old)+funded*(after-1)
                account_observer(day, strategy, instruments.copy(), old.copy()/nav,
                                 stock_pnl.copy()/nav, cost/nav)
    daily = pd.DataFrame(records, columns=["trade_date", "strategy", "net_return", "nav", "turnover_one_way",
        "cost_fraction", "missing_weight", "official_return", "planned_notional_fraction", "missing_fill_quote_fraction"])
    if cost_model is not None:
        columns = ["commission_cny", "stamp_cny", "transfer_cny", "half_spread_cny",
                   "impact_cny", "buy_cny", "sell_cny", "cash_cny", "overlay_scale",
                   "estimated_cost_saved_bp", "overnight_pnl_cny", "intraday_pnl_cny",
                   "reserved_buy_fraction", *FILL_DIAGNOSTICS]
        daily[columns] = pd.DataFrame(component_records, columns=columns)
    if delisting_zero_marks is not None:
        daily['delisting_write_down_cny'] = write_down_records
    return daily


def paired_arm_metrics(ledgers, windows):
    """Measure the change from full to cost-aware tilt on the same daily path."""
    active = ledgers.loc[ledgers.strategy.eq(WEEKLY.primary_strategy)]
    returns = active.pivot(index="trade_date", columns="variant", values="net_return")
    paired = returns[list(COMPARISON_ARMS)].to_numpy()
    if not np.isfinite(paired).all() or (paired <= -1).any():
        raise ValueError("Both portfolio arms need the same complete evaluation calendar")
    baseline, candidate = COMPARISON_ARMS
    rows = []
    for label, (first, last) in windows:
        sample = returns.loc[first:last]
        if len(sample) < 20:
            raise ValueError("Paired inference requires at least one full 20-session block")
        log_gap = np.log1p(sample[candidate]) - np.log1p(sample[baseline])
        limits = np.expm1(np.quantile(log_gap.to_numpy()[block_indices(len(sample))].mean(axis=1), [.025, .975]) * 252)
        accounts = active.loc[active.trade_date.between(first, last)].groupby("variant")
        turnover = accounts.turnover_one_way.mean() * 252
        costs = accounts.cost_fraction.mean() * 252
        rows.append({"window": label, "sessions": len(sample),
                     "geometric_net_change_annual": np.expm1(252 * log_gap.mean()),
                     "net_change_ci_low": limits[0], "net_change_ci_high": limits[1],
                     "turnover_reduction_annual": turnover[baseline] - turnover[candidate],
                     "cost_reduction_annual": costs[baseline] - costs[candidate]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--strategies", nargs="+", help="Freeze these enhanced strategies alongside the two controls")
    parser.add_argument("--research-2024", action="store_true", help="Report only the 2020–2024 research period")
    parser.add_argument("--cost-components", action="store_true", help="Fund trades with explicit fees and liquidity impact")
    parser.add_argument("--compare-cost-aware", action="store_true",
                        help="Compare two prior-close sizing arms on the frozen weekly targets")
    parser.add_argument("--opening-auction", type=Path,
                        help="Compare CNY 100m and 1bn using matched opening auction shares")
    parser.add_argument("--auction-source", help="Attribution for the opening-auction quantity file")
    parser.add_argument("--audited-release", type=Path, help="A-Share company-action verified price release JSON")
    parser.add_argument("--readiness-ledger", type=Path, help="Verified CSI 1000 readiness ledger")
    parser.add_argument("--weekly-receipts", type=Path, help="Point-in-time receipts for every weekly opening")
    parser.add_argument("--receipt-files", type=Path, help="Directory with immutable source receipt files")
    args = parser.parse_args()
    if args.opening_auction is not None and (not args.cost_components or args.strategies or args.compare_cost_aware
                                             or not args.audited_release or not args.auction_source):
        parser.error("Auction capacity requires the frozen weekly study, audited prices and auction provenance")
    if args.opening_auction is None and (args.auction_source or args.audited_release):
        parser.error("Auction provenance and audited prices require --opening-auction")
    if args.compare_cost_aware and (not args.cost_components or args.strategies):
        parser.error("Cost-aware comparison requires the frozen weekly archive and component execution")
    model = None
    if args.cost_components:
        if not args.research_2024 or not args.readiness_ledger:
            parser.error("The 2024 cutoff and a readiness ledger are required for component execution")
        try:
            require_archive_coverage(args.readiness_ledger, "000852", "2014-11-03", "2024-12-31",
                                     calendar_path=PANEL / "calendar.csv")
        except AdmissionError as error:
            parser.error(str(error))
        model = CostModel(add_exchange_fees=args.opening_auction is not None)
    selected = args.strategies
    strict = model is not None and not selected
    archive = args.study / "cost-10/weights.parquet"
    if strict:
        selection = json.loads((args.study / "selection.json").read_text())
        if selection.get("policy") != WEEKLY.manifest() or selection.get("holdout_accessed") is not False:
            parser.error("Component execution requires a target archive from the frozen weekly policy")
        try:
            calendar, expected, proof = weekly_input_proof(PANEL / "calendar.csv", args.readiness_ledger,
                                                     args.weekly_receipts, args.receipt_files,
                                                     "2020-01-01", "2024-12-31")
            if proof != selection.get("decision_proof") or set(selection["weekly_dates"]) != expected:
                raise AdmissionError("Receipt or calendar provenance differs from the frozen target archive")
            if args.opening_auction is not None:
                receipts = pd.read_csv(args.weekly_receipts, dtype=str)
                commit = receipts[["execution_date", "cutoff"]].drop_duplicates()
                if any(utc(row.cutoff) >= utc(f"{row.execution_date}T09:15:00+08:00")
                       for row in commit.itertuples(index=False)):
                    raise AdmissionError("The committed orders require a cutoff before the 09:15 opening auction")
        except AdmissionError as error:
            parser.error(str(error))
        selected = [WEEKLY.primary_strategy]
        archive = args.study / "targets.parquet"
    elif not selected:
        selected = [json.loads((args.study / "selection.json").read_text())["selected_on_2021"]]
    controls = tuple(sorted({MATCHED_CONTROLS.get(name, "B0") for name in selected} - {"official", "B0", "F1"})) if model else ()
    names = {"B0", "F1", *selected, *controls}
    filters = [("strategy", "in", sorted(names))]
    if model:
        filters.append(("trade_date", "<=", "2024-12-31"))
    with archive.open("rb") as file:
        if strict:
            if file_digest(file, "sha256").hexdigest() != selection.get("targets_sha256"):
                parser.error("The frozen target archive differs from its manifest")
            file.seek(0)
        weights = pd.read_parquet(file, filters=filters)
    if args.research_2024 and weights["trade_date"].max() > "2024-12-31":
        raise ValueError("Requested research period crosses the end of 2024")
    if model:
        if set(weights.strategy) != names:
            raise ValueError("Missing frozen targets or same-schedule passive controls")
        schedules = weights.groupby("strategy").trade_date.agg(set)
        if strict and (not selection["weekly_dates"]
                       or schedules[WEEKLY.primary_strategy] != set(selection["weekly_dates"])
                       or schedules["F1"] != schedules[WEEKLY.primary_strategy]):
            raise ValueError("Targets differ from the frozen weekly calendar")
        for name in selected:
            control = MATCHED_CONTROLS.get(name)
            if control in controls and schedules[name] != schedules[control]:
                raise ValueError(f"Target calendar differs from the passive control for {name}")
        series = pd.read_csv(PROJECT / "data/baseline/csi1000-20261125/daily_benchmark.csv",
                             usecols=["trade_date", "official_total_return"])
        official = series.loc[series.trade_date.le("2024-12-31")].set_index("trade_date").official_total_return
    else:
        _, _, _, official = benchmark("000852")
    audited_history, auction, inputs = None, None, {}
    if args.opening_auction is not None:
        release = json.loads(args.audited_release.read_text())
        audited_history = args.audited_release.with_name("history.parquet")
        with audited_history.open("rb") as file:
            history_digest = file_digest(file, "sha256").hexdigest()
        expected_digest = release["files"][f'{release["dataset"]}/history.parquet']
        if (release["acceptance"]["research_dataset_passed"] is not True
                or release["acceptance"]["holdout_accessed"] is not False or history_digest != expected_digest):
            parser.error("Audited price history does not match its accepted release")
        auction = read_auction_volume(args.opening_auction)
        with args.opening_auction.open("rb") as file:
            inputs = {"auction_source": args.auction_source, "auction_sha256": file_digest(file, "sha256").hexdigest(),
                      "audited_history_sha256": history_digest, "auction_participation": AUCTION_PARTICIPATION,
                      "auction_cash_policy": "prior_close_cash_reserved_at_upper_limit",
                      "commission_bp_excluding_exchange_fees": model.commission_bp,
                      "half_spread_bp": model.half_spread_bp, "impact_coefficient": model.impact_coefficient}
    args.output.mkdir(parents=True, exist_ok=model is None)
    windows = [("history_2022_2024", ("2022-01-01", "2024-12-31")), ("2024", ("2024-01-01", "2024-12-31"))] if args.research_2024 else [
        ("test_early", EARLY), ("test_recent", RECENT)]
    market = market_data(weights, opening_only=model is not None, audited_history=audited_history,
                         calendar=calendar if audited_history is not None else None)
    daily, reports = [], []
    variants = ("open",) if strict else (("open", "open_retry5", "open_staged3") if model else MODES)
    sizes = (WEEKLY.capital_cny, INSTITUTIONAL_CAPITAL_CNY) if auction is not None else (None,)
    for bp in ((0,) if model else (10, 20)):
        for variant in variants:
            arms = tuple(zip(COMPARISON_ARMS, (None, OVERLAY_PENALTY_BP), strict=True)
                         ) if args.compare_cost_aware else ((variant, None),)
            for name, penalty in arms:
                for capital in sizes:
                    r = replay(weights, market, official, variant, bp, cost_model=model,
                               prior_close_sizing=args.compare_cost_aware or auction is not None,
                               overlay_penalty_bp=penalty, capital_cny=capital, auction_volume=auction)
                    scenario = {"variant": name, "cost_bp": None if model else bp,
                                "fee_model": "components" if model else "flat", "target_penalty_bp": penalty,
                                "capital_cny": capital if capital is not None else WEEKLY.capital_cny}
                    daily.append(r.assign(**scenario))
                    for window, limits in windows:
                        m = summarize(r, WEEKLY.official_total_return, *limits, window, extra_references=controls)
                        if auction is not None:
                            accounts = r.loc[r.trade_date.between(*limits)].groupby("strategy")
                            orders = accounts[list(FILL_DIAGNOSTICS)].sum()
                            desired = orders.desired_cny.replace(0, np.nan)
                            diagnostics = orders[list(FILL_DIAGNOSTICS[1:])].div(desired, axis=0)
                            diagnostics.columns = diagnostics.columns.str.removesuffix("_cny") + "_of_intended"
                            diagnostics["cost_annual_fraction"] = 252 * accounts.cost_fraction.mean()
                            m = m.join(diagnostics, on="strategy", validate="many_to_one")
                        reports.append(m.assign(**scenario))
                    print(name, bp, capital, flush=True)
    ledgers = pd.concat(daily, ignore_index=True)
    ledgers.to_csv(args.output / "daily.csv", index=False)
    pd.concat(reports, ignore_index=True).to_csv(args.output / "metrics.csv", index=False)
    if args.compare_cost_aware:
        paired_arm_metrics(ledgers, windows).to_csv(args.output / "paired_impact.csv", index=False)
    if inputs:
        (args.output / "auction_inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
