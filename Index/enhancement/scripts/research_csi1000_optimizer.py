"""Compare dated CSI 1000 targets in a conditional, opening-price research replay."""

import argparse
import json
from pathlib import Path

import clarabel
import numpy as np
import pandas as pd
from scipy import sparse as sp

from build_factor_risk import PROJECT, STOCKS, TRADING_YEAR


SIGNALS = ["earnings_yield_ttm", "roe_proxy", "momentum_252d_skip21d", "momentum_20d"]
STRATEGIES = {
    "B0": (None, 1), "F1": ("mix", 1), "O1": ("mix", 1), "O2": ("neutral", 1),
    "O2_low_turn": ("neutral", 3), "O_quality": ("quality", 1),
    "O_momentum": ("momentum", 1), "O_reversal": ("reversal", 1), "O2_te2": ("neutral", 1),
    "O_minrisk": ("mix", 1),
}


def ranked(series):
    ranks = series.rank(pct=True)
    return (2 * (ranks - ranks.mean())).fillna(0).to_numpy(dtype=float)


def prepare(risk_root, first):
    risk = pd.read_parquet(risk_root / "stock_inputs.parquet", filters=[("risk_date", ">=", first)])
    with np.load(risk_root / "factor_covariances.npz") as file:
        factor_names = list(file["factors"])
        covariances = dict(zip(file["risk_dates"], file["covariance_daily"], strict=True))
    ids = sorted(risk["security_id"].unique())
    filt = [("security_id", "in", ids), ("canonical_security_day", "=", True)]
    feature_cols = ["trade_date", "available_date", "security_id", *SIGNALS, "amount_mean_20d", "market_beta_60d"]
    quote_cols = ["trade_date", "security_id", "instrument_id", "open", "close", "pre_close",
                  "observed_trade", "qfq_status", "qfq_return_1d", "is_st", "trade_status"]
    years = range(int(risk["weight_as_of"].min()[:4]), int(risk["risk_date"].max()[:4]) + 1)
    f, q = [], []
    for year in years:
        relative = f"daily/year={year}/data.parquet"
        f.append(pd.read_parquet(STOCKS / "daily_factors_amount_verified_v1" / relative,
                               columns=feature_cols, filters=filt))
        q.append(pd.read_parquet(STOCKS / "daily_qfq_amount_verified_v1" / relative,
                               columns=quote_cols, filters=filt))
    features = pd.concat(f, ignore_index=True)
    features["trade_date"] = features["trade_date"].astype(str)
    features["available_date"] = features["available_date"].astype(str)
    quotes = pd.concat(q, ignore_index=True)
    quotes["trade_date"] = quotes["trade_date"].astype(str)
    return risk, factor_names, covariances, features, quotes, ids


def price_limit_fraction(rows, trade_date):
    code = rows["instrument_id"].fillna("").astype(str)
    star = code.str.startswith(("sh.688", "sh.689")).to_numpy()
    chinext = code.str.startswith("sz.30").to_numpy() & (str(trade_date)[:10] >= "2020-08-24")
    return np.where(star | chinext, .20, np.where(rows["is_st"].eq(1), .05, .10))


def prepare_day(quotes, ids):
    rows = quotes.set_index("security_id", verify_integrity=True).reindex(ids)
    marks = rows["qfq_return_1d"].where(rows["qfq_status"].eq("linked"))
    marks = marks.mask(rows["qfq_status"].eq("no_trade") & rows["trade_status"].eq(0), 0)
    open_ = rows["open"].to_numpy(dtype=float)
    reference = rows["pre_close"].to_numpy(dtype=float)
    close = rows["close"].to_numpy(dtype=float)
    tradable = rows["observed_trade"].eq(True).to_numpy() & (open_ > 0) & (reference > 0)
    # The conservative opening-price approximation blocks the order side at the opening limit.
    limit = price_limit_fraction(rows, quotes["trade_date"].iat[0])
    up = np.floor(reference * (1 + limit) * 100 + 0.5 + 1e-9) / 100
    down = np.floor(reference * (1 - limit) * 100 + 0.5 + 1e-9) / 100
    valid_split = tradable & np.isfinite(marks.to_numpy(dtype=float)) & (close > 0)
    intraday = np.divide(close, open_, out=np.ones(len(ids)), where=valid_split)
    gross = 1 + marks.fillna(0).to_numpy(dtype=float)
    overnight = gross / intraday
    return gross, overnight, intraday, tradable & (open_ < up - 1e-8), tradable & (open_ > down + 1e-8), marks.isna().to_numpy()


def research_inputs(basket, features, factors, covariance, risk_date):
    names = basket["security_id"]
    date = basket["weight_as_of"].unique().item()
    values = features.loc[features["trade_date"].eq(date)].set_index("security_id", verify_integrity=True).reindex(names)
    known = values["available_date"].le(risk_date)
    coverage = {key: float(values[key].where(known).notna().mean()) for key in SIGNALS}
    base = [ranked(values[v].where(known)) for v in SIGNALS]
    blend = np.mean(base[:3], axis=0)
    industry_cols = [name for name in factors if name.startswith("industry_")]
    industry = basket[industry_cols].to_numpy(dtype=float)
    raw_beta = values["market_beta_60d"].where(known)
    beta = raw_beta.fillna(raw_beta.median()).fillna(1).to_numpy(dtype=float)
    design = np.column_stack([industry, beta, basket["size"]])
    neutral = blend - design @ np.linalg.lstsq(design, blend, rcond=None)[0]
    neutral = ranked(pd.Series(neutral))
    scores = {"mix": blend, "neutral": neutral, "quality": base[1], "momentum": base[2], "reversal": -base[3]}
    eigval, eigvec = np.linalg.eigh(covariance)
    if eigval.min() < -1e-12:
        raise ValueError(f"Invalid covariance on {risk_date}")
    root = np.sqrt(eigval.clip(0))[:, None] * eigvec.T
    factor_load = root @ basket[factors].to_numpy().T
    adv = values["amount_mean_20d"].where(known).fillna(0).clip(lower=0).to_numpy()
    return scores, coverage, industry, beta, factor_load, adv


def solve_target(benchmark, current, outside, score, industry, beta, factor_load, d, cfg, strategy, multiplier,
                 *, restore=False, active_share_limit=None, expected_alpha=None,
                 size_exposure=None, size_active_limit=None, trade_cost=None, risk_cap=None):
    """Sparse second-order cone program in active weight, absolute trades and factor risk."""
    n, k = len(benchmark), len(factor_load)
    eq = cfg["construction"]["equity_constraints"]
    turn_limit = 1.0 if restore or current.sum() + outside < 1e-8 else eq["one_way_turnover_limit"]
    cap = np.maximum(benchmark, eq["single_name_abs_weight_cap_floor_at_benchmark"])
    bound = eq["single_name_active_weight_limit"]
    if strategy == "O_minrisk":
        bound = np.minimum(bound, .50 * benchmark)
    upper, lower = np.minimum(cap - benchmark, bound), np.maximum(-benchmark, -bound)
    eye = sp.eye(n, format="csc")
    K = sp.eye(k, format="csc")

    def block(a, u=None, z=None, v=None):
        parts = [a, sp.csc_matrix((a.shape[0], n)) if u is None else u,
                 sp.csc_matrix((a.shape[0], k)) if z is None else z]
        if active_share_limit is not None:
            parts.append(sp.csc_matrix((a.shape[0], n)) if v is None else v)
        return sp.hstack(parts, format="csc")

    ones = sp.csc_matrix(np.ones((1, n)))
    model = sp.vstack([block(ones), block(-factor_load, z=K)], format="csc")
    x = current - benchmark
    expo = np.vstack([industry.T, beta])
    width = np.r_[np.repeat(eq["industry_active_weight_limit"], industry.shape[1]), eq["market_beta_active_limit"]]
    if size_exposure is not None:
        if size_active_limit is None or size_active_limit < 0:
            raise ValueError("An active size limit is required with a size exposure")
        expo = np.vstack([expo, size_exposure])
        width = np.r_[width, size_active_limit]
    limits = sp.vstack([block(eye), block(-eye), block(eye, -eye), block(-eye, -eye),
                        block(sp.csc_matrix((1, n)), u=ones), block(expo), block(-expo)], format="csc")
    rhs = np.r_[upper, -lower, x, -x, 2 * turn_limit - outside, width, width]
    if active_share_limit is not None:
        limits = sp.vstack([limits, block(eye, v=-eye), block(-eye, v=-eye),
                            block(sp.csc_matrix((1, n)), v=ones)], format="csc")
        rhs = np.r_[rhs, np.zeros(2*n), 2*active_share_limit]
    tilt = benchmark * (1 + cfg["construction"]["score_tilt_strength"] * score)
    aim = tilt / tilt.sum() - benchmark
    alpha_floor = None
    if strategy == "O_minrisk" and not restore:
        alpha_floor = float(score @ aim)
        limits = sp.vstack([limits, block(-score[None, :])], format="csc")
        rhs = np.r_[rhs, -alpha_floor]
    if risk_cap is None:
        risk_cap = min(eq["annualized_tracking_error_limit"], .02) if strategy in {"O2_te2", "O_minrisk"} else eq["annualized_tracking_error_limit"]
    te_bound = risk_cap / np.sqrt(TRADING_YEAR)
    cone = sp.vstack([block(sp.csc_matrix((1,n))), block(-sp.diags(np.sqrt(d))),
                      block(sp.csc_matrix((k,n)), z=-K)], format="csc")
    matrix = sp.vstack([model, limits, cone], format="csc")
    rhs = np.r_[np.zeros(k + 1), rhs, te_bound, np.zeros(n + k)]
    if restore:
        # Recover the same hard risk/exposure constraints using the smallest required turnover.
        hessian = np.r_[1e-4 * np.ones(n), np.zeros(n + k)]
        linear = np.r_[np.zeros(n), np.ones(n), np.zeros(k)]
    elif strategy == "F1":
        if ((aim >= lower).all() and (aim <= upper).all() and (abs(expo @ aim) <= width).all()
                and np.abs(aim - x).sum() + outside <= 2 * turn_limit
                and np.square(factor_load @ aim).sum() + d @ aim**2 <= te_bound**2
                and (active_share_limit is None or np.abs(aim).sum()/2 <= active_share_limit)):
            return benchmark + aim, "tilt_feasible"
        hessian = np.r_[np.ones(n), np.zeros(n + k)]
        linear = np.r_[-aim, np.full(n, 1e-10), np.zeros(k)]
    elif strategy == "O_minrisk":
        horizon = cfg["signals"]["forecast_horizon_sessions"]
        hessian = np.r_[2*horizon*d, np.zeros(n), np.full(k, 2*horizon)]
        linear = np.r_[np.zeros(n), np.full(n, 5e-5), np.zeros(k)]
    else:
        risk_penalty = cfg["construction"]["risk_penalty"] * cfg["signals"]["forecast_horizon_sessions"]
        cost = cfg["execution"]["cost_bp_per_traded_side"] / 1e4 * multiplier
        hessian = np.r_[2 * risk_penalty * d, np.zeros(n), np.full(k, 2 * risk_penalty)]
        alpha = cfg["construction"]["score_expected_return_scale_per_horizon"] * score if expected_alpha is None else expected_alpha
        costs = np.full(n, cost) if trade_cost is None else trade_cost
        linear = np.r_[-alpha, costs, np.zeros(k)]
    if active_share_limit is not None:
        hessian = np.r_[hessian, np.zeros(n)]
        linear = np.r_[linear, np.zeros(n)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.max_iter = 120
    settings.tol_feas = 1e-8
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-7
    cones = [clarabel.ZeroConeT(k+1), clarabel.NonnegativeConeT(limits.shape[0]), clarabel.SecondOrderConeT(n+k+1)]
    # Use percentage points for active weights in the solver and decimals in the ledger.
    result = clarabel.DefaultSolver(sp.diags(hessian, format="csc"), linear*100, matrix, rhs*100, cones, settings).solve()
    status = str(result.status)
    if status not in {"Solved", "AlmostSolved"}:
        return None, status
    a = np.asarray(result.x[:n]) / 100
    risk = float(np.square(factor_load @ a).sum() + d @ a**2)
    if (abs(a.sum()) > 1e-6 or (a > upper + 1e-6).any() or (a < lower - 1e-6).any()
            or (abs(expo @ a) > width + 1e-6).any() or np.abs(a - x).sum() + outside > 2 * turn_limit + 1e-6
            or np.sqrt(risk) > te_bound + 1e-6 or (alpha_floor is not None and score @ a < alpha_floor - 1e-6)
            or (active_share_limit is not None and np.abs(a).sum()/2 > active_share_limit + 1e-6)):
        return None, "constraint_audit_failed"
    w = np.maximum(benchmark + a, 0)
    return w / w.sum(), status


def trade(holding, cash, target, buys, sells, capacity, fee):
    pre_open = holding.sum() + cash
    delta = target * pre_open - holding
    sell = np.where(sells, np.minimum(np.maximum(-delta, 0), capacity), 0)
    buy = np.where(buys, np.minimum(np.maximum(delta, 0), capacity), 0)
    cash += sell.sum() * (1 - fee)
    if buy.sum() > 0:
        buy *= min(1.0, cash / (buy.sum() * (1 + fee)))
    cash -= buy.sum() * (1 + fee)
    assert cash >= -1e-6
    return holding + buy - sell, max(0, cash), (buy.sum() + sell.sum()) * fee, (buy.sum() + sell.sum()) / pre_open / 2


def replay(cfg, risk, factors, covariances, features, quotes, ids, official, cost_bps, strategies):
    periods = {day: basket.sort_values("security_id") for day, basket in risk.groupby("risk_date")}
    id_index = pd.Index(ids)
    values = {key: np.zeros(len(ids)) for key in strategies}
    cash = dict.fromkeys(strategies, cfg["execution"]["initial_capital_cny"])
    fee = cost_bps / 1e4
    record, orders, target_rows = [], [], []
    adv_keep = np.zeros(len(ids))
    for date, group in quotes.loc[quotes["trade_date"].isin(official.index)].groupby("trade_date", sort=True):
        if date < min(periods):
            continue
        gross, overnight, intraday, buys, sells, missing = prepare_day(group, ids)
        if date in periods:
            basket = periods[date]
            loc = id_index.get_indexer(basket["security_id"])
            b = basket["benchmark_weight"].to_numpy(dtype=float)
            d = basket["specific_variance_daily"].to_numpy(dtype=float)
            scores, observed, H, beta, L, adv = research_inputs(basket, features, factors, covariances[date], date)
            present = np.zeros(len(ids), dtype=bool)
            present[loc] = True
        for strategy in strategies:
            score, multiplier = STRATEGIES[strategy]
            holding = values[strategy]
            nav = holding.sum() + cash[strategy]
            amount_missing = holding[missing].sum() / nav
            turnover, cost = 0.0, 0.0
            if date in periods:
                initial = holding.sum() < 1e-6
                current = holding / nav
                if strategy == "B0":
                    w, status = b, "baseline"
                else:
                    outside = current[~present].sum()
                    w, status = solve_target(b, current[loc], outside, scores[score], H, beta, L, d, cfg, strategy, multiplier)
                    if w is None:
                        original_status = status
                        w, status = solve_target(b, current[loc], outside, scores[score], H, beta, L, d, cfg,
                                                 strategy, multiplier, restore=True)
                        status = f"{original_status}_restored" if w is not None else f"{original_status}_recovery_{status}"
                    if w is None:
                        w, status = b, f"{status}_passive"
                holding = holding * overnight
                if w is not None:
                    target = np.zeros(len(ids))
                    target[loc] = w
                    participation = cfg["execution"]["max_trade_fraction_of_prior_adv_20"]
                    capacity = participation * adv_keep.copy()
                    capacity[loc] = participation * adv
                    holding, cash[strategy], cost, turnover = trade(holding, cash[strategy], target, buys, sells, capacity, fee)
                    a = w - b
                    predicted_te = np.sqrt(TRADING_YEAR * (np.square(L @ a).sum() + d @ a**2))
                    planned_turnover = (abs(w - current[loc]).sum() + current[~present].sum()) / 2
                    target_rows.append(pd.DataFrame({"trade_date": date, "strategy": strategy,
                         "security_id": basket["security_id"].to_numpy(), "instrument_id": basket["instrument_id"].to_numpy(),
                         "target_weight": w, "benchmark_weight": b,
                         "executed_weight": holding[loc] / (holding.sum() + cash[strategy])}))
                else:
                    predicted_te = np.nan
                    planned_turnover = 0.0
                orders.append({"trade_date": date, "strategy": strategy, "status": status, "initial": initial,
                               "predicted_te_annual": predicted_te, "turnover_one_way": turnover, "cost": cost,
                               "planned_turnover_one_way": planned_turnover,
                               "coverage_min": min(observed.values())})
                holding = holding * intraday
            else:
                holding = holding * gross
            values[strategy] = holding
            new_nav = holding.sum() + cash[strategy]
            record.append((date, strategy, new_nav / nav - 1, new_nav, turnover, cost / nav, amount_missing,
                           cash[strategy] / new_nav, official[date]))
        if date in periods:
            adv_keep[loc] = adv
    cols = ["trade_date","strategy","net_return","nav","turnover_one_way","cost_fraction","missing_weight","cash_weight","official_return"]
    return pd.DataFrame(record, columns=cols), pd.DataFrame(orders), pd.concat(target_rows, ignore_index=True)


def evaluate(daily):
    control = daily.loc[daily["strategy"].eq("B0")].set_index("trade_date")["net_return"]
    results = []
    for strategy, rows in daily.groupby("strategy", sort=False):
        for sample, block in (("validation", rows.loc[rows["trade_date"].lt("2025-01-01")]),
                              ("test", rows.loc[rows["trade_date"].ge("2025-01-01")])):
            for benchmark, reference in (("H00852", block["official_return"]), ("B0", block["trade_date"].map(control))):
                n = len(block)
                active = block["net_return"] - reference
                te = active.std() * np.sqrt(TRADING_YEAR)
                excess = ((1 + block["net_return"]).prod() / (1 + reference).prod()) ** (TRADING_YEAR / n) - 1
                results.append((strategy, sample, benchmark, n, active.mean()*TRADING_YEAR, excess, te,
                                active.mean()*TRADING_YEAR/te if te > 0 else np.nan,
                                block["turnover_one_way"].sum()*TRADING_YEAR/n, block["cost_fraction"].sum()*TRADING_YEAR/n,
                                block["missing_weight"].max()))
    return pd.DataFrame(results, columns=["strategy","sample","benchmark","days","active_arithmetic_annual",
          "active_geometric_annual","tracking_error_annual","active_sharpe","turnover_annual","cost_annual","max_missing_weight"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT / "config/research-v1.json")
    parser.add_argument("--risk", type=Path, default=PROJECT / "data/risk/csi1000-calibrated-v2")
    parser.add_argument("--cost", type=float, default=10)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=[s for s in STRATEGIES if s != "O_minrisk"])
    args = parser.parse_args()
    if "B0" not in args.strategies or len(set(args.strategies)) < 2:
        parser.error("Select B0 and at least one enhanced strategy")
    cfg = json.loads(args.config.read_text())
    risk, factors, f, inputs, quotes, ids = prepare(args.risk, "2024-01-01")
    official = pd.read_csv(PROJECT / "data/baseline/csi1000-20261125/daily_benchmark.csv").set_index("trade_date")["official_total_return"]
    daily, orders, targets = replay(cfg, risk, factors, f, inputs, quotes, ids, official, args.cost, dict.fromkeys(args.strategies))
    scores = evaluate(daily)
    candidates = scores.query("sample == 'validation' and benchmark == 'H00852' and strategy != 'B0'")
    selected = candidates.sort_values(["active_sharpe", "strategy"], ascending=[False, True])["strategy"].iat[0]
    args.output.mkdir(parents=True)
    daily.to_csv(args.output / "daily.csv", index=False)
    orders.to_csv(args.output / "rebalance_audit.csv", index=False)
    targets.to_parquet(args.output / "target_and_executed_weights.parquet", index=False)
    scores.to_csv(args.output / "metrics.csv", index=False)
    verified = risk.groupby("risk_date")[["weight_publication_before_execution_verified", "execution_membership_verified"]].all()
    meta = {"scope": "conditional research replay using archived monthly benchmark rosters and synthetic opening fills",
            "rebalance_dates_with_both_publication_and_membership_verified": int(verified.all(axis=1).sum()),
            "selected_on_2024": selected, "cost_bps_each_side": args.cost,
            "start": daily["trade_date"].min(), "end": daily["trade_date"].max()}
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(scores.query("benchmark=='H00852'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
