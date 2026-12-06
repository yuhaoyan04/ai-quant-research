"""Hold portfolio targets fixed and compare opening, VWAP and multi-day execution."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.decision_ledger import weekly_input_proof
from index_build.execution_costs import CostModel, cost_aware_scale, execute_funded
from index_build.governance import AdmissionError, require_archive_coverage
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


def market_data(weights, *, opening_only=False):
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


def replay(weights, market, official, variant, bp, *, cost_model=None, prior_close_sizing=False, overlay_penalty_bp=None):
    if (prior_close_sizing and (cost_model is None or variant != "open")
            or overlay_penalty_bp is not None and not prior_close_sizing):
        raise ValueError("The cost-aware comparison requires prior-close orders and funded opening execution")
    instruments = pd.Index(sorted(weights["security_id"].unique()))
    targets = {d: part.pivot(index="security_id", columns="strategy", values="target_weight").reindex(instruments).fillna(0)
               for d, part in weights.groupby("trade_date")}
    names = sorted(weights["strategy"].unique())
    holding = {s: np.zeros(len(instruments)) for s in names}
    cash = dict.fromkeys(names, WEEKLY.capital_cny if cost_model is not None else 1e8)
    goal = {}
    countdown = dict.fromkeys(names, 0)
    fee = bp / 10000
    records = []
    component_records = []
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
        if any(countdown.values()) and variant.endswith("vwap"):
            before, after, buy, sell, valid_quote = price_split(rows, instruments, gross, variant)
            if variant == "tail_vwap":
                capacity *= .10
        for strategy in names:
            old = holding[strategy]
            nav = old.sum() + cash[strategy]
            turn, cost, desired_notional, missing_execution_notional = 0., 0., 0., 0.
            components = np.zeros(5)
            bought, sold = 0., 0.
            scale, savings_bp = np.nan, 0.
            diagnostics = dict.fromkeys(FILL_DIAGNOSTICS, 0.)
            if cost_model is not None and (old[missing] > 0).any():
                raise ValueError(f"Unverified mark for a held position in {strategy} on {day}")
            if countdown[strategy]:
                now = old * before
                open_nav = now.sum() + cash[strategy]
                if prior_close_sizing:
                    target = today[strategy].to_numpy()
                    if overlay_penalty_bp is not None and strategy == WEEKLY.primary_strategy:
                        passive = today[WEEKLY.passive_control].to_numpy()
                        scale, savings_bp = cost_aware_scale(
                            passive, target, old, cash[strategy], adv, daily_volatility,
                            day=day, model=cost_model, target_penalty_bp=overlay_penalty_bp)
                        target = passive + scale * (target - passive)
                    planned = (target * nav - old) * before
                elif today is not None and strategy in today:
                    goal[strategy] = today[strategy].to_numpy() * open_nav
                else:
                    goal[strategy] = goal[strategy] * before
                if not prior_close_sizing:
                    gap = goal[strategy] - now
                    planned = gap / countdown[strategy] if variant == "open_staged3" else gap
                desired_notional = np.abs(planned).sum() / open_nav
                if valid_quote is not None:
                    missing_execution_notional = np.abs(planned[~valid_quote]).sum() / open_nav
                target = (now + planned) / open_nav
                if cost_model is None:
                    funded, cash[strategy], cost, turn = trade(now, cash[strategy], target, buy, sell, capacity, fee)
                else:
                    funded, cash[strategy], buy_fill, sell_fill, components = execute_funded(
                        now, cash[strategy], target.clip(min=0), buy, sell, capacity, adv, daily_volatility,
                        day=day, model=cost_model, diagnostics=diagnostics)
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
                component_records.append((*components, bought, sold, cash[strategy], scale, savings_bp,
                                          *(diagnostics[k] for k in FILL_DIAGNOSTICS)))
    daily = pd.DataFrame(records, columns=["trade_date", "strategy", "net_return", "nav", "turnover_one_way",
        "cost_fraction", "missing_weight", "official_return", "planned_notional_fraction", "missing_fill_quote_fraction"])
    if cost_model is not None:
        columns = ["commission_cny", "stamp_cny", "transfer_cny", "half_spread_cny",
                   "impact_cny", "buy_cny", "sell_cny", "cash_cny", "overlay_scale",
                   "estimated_cost_saved_bp", *FILL_DIAGNOSTICS]
        daily[columns] = pd.DataFrame(component_records, columns=columns)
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
    parser.add_argument("--readiness-ledger", type=Path, help="Verified CSI 1000 readiness ledger")
    parser.add_argument("--weekly-receipts", type=Path, help="Point-in-time receipts for every weekly opening")
    parser.add_argument("--receipt-files", type=Path, help="Directory with immutable source receipt files")
    args = parser.parse_args()
    if args.compare_cost_aware and (not args.cost_components or args.strategies):
        parser.error("Cost-aware comparison requires the frozen weekly archive and component execution")
    model = None
    if args.cost_components:
        if not args.research_2024 or not args.readiness_ledger:
            parser.error("The 2024 cutoff and a readiness ledger are required for component execution")
        try:
            require_archive_coverage(args.readiness_ledger, "000852", "2014-11-03", "2024-12-31")
        except AdmissionError as error:
            parser.error(str(error))
        model = CostModel()
    selected = args.strategies
    strict = model is not None and not selected
    archive = args.study / "cost-10/weights.parquet"
    if strict:
        selection = json.loads((args.study / "selection.json").read_text())
        if selection.get("policy") != WEEKLY.manifest() or selection.get("holdout_accessed") is not False:
            parser.error("Component execution requires a target archive from the frozen weekly policy")
        try:
            _, expected, proof = weekly_input_proof(PANEL / "calendar.csv", args.readiness_ledger,
                                                     args.weekly_receipts, args.receipt_files,
                                                     "2020-01-01", "2024-12-31")
            if proof != selection.get("decision_proof") or set(selection["weekly_dates"]) != expected:
                raise AdmissionError("Receipt or calendar provenance differs from the frozen target archive")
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
    args.output.mkdir(parents=True, exist_ok=model is None)
    windows = [("history_2022_2024", ("2022-01-01", "2024-12-31")), ("2024", ("2024-01-01", "2024-12-31"))] if args.research_2024 else [
        ("test_early", EARLY), ("test_recent", RECENT)]
    market = market_data(weights, opening_only=model is not None)
    daily, reports = [], []
    variants = ("open",) if strict else (("open", "open_retry5", "open_staged3") if model else MODES)
    for bp in ((0,) if model else (10, 20)):
        for variant in variants:
            arms = tuple(zip(COMPARISON_ARMS, (None, OVERLAY_PENALTY_BP), strict=True)
                         ) if args.compare_cost_aware else ((variant, None),)
            for name, penalty in arms:
                r = replay(weights, market, official, variant, bp, cost_model=model,
                           prior_close_sizing=args.compare_cost_aware, overlay_penalty_bp=penalty)
                scenario = {"variant": name, "cost_bp": None if model else bp,
                            "fee_model": "components" if model else "flat", "target_penalty_bp": penalty}
                daily.append(r.assign(**scenario))
                for window, limits in windows:
                    m = summarize(r, WEEKLY.official_total_return, *limits, window, extra_references=controls)
                    reports.append(m.assign(**scenario))
                print(name, bp, flush=True)
    ledgers = pd.concat(daily, ignore_index=True)
    ledgers.to_csv(args.output / "daily.csv", index=False)
    pd.concat(reports, ignore_index=True).to_csv(args.output / "metrics.csv", index=False)
    if args.compare_cost_aware:
        paired_arm_metrics(ledgers, windows).to_csv(args.output / "paired_impact.csv", index=False)


if __name__ == "__main__":
    main()
