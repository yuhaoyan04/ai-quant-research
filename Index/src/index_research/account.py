"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from .optimizer import solve_consensus
from .constraints import solve_guarded
from .execution import CostModel, public_rates, execute_funded
from .config import MEAN, PASSIVE, AUX
from .feedback import ReferenceBook


@dataclass
class Account:
    arm: str
    holdings: np.ndarray
    cash: float


def scaled(root, d, k):
    return (root, d) if k == 1.0 else (root * np.sqrt(k), d * k)


def target(account, ids, basket, risk, scores, execution, day, k):
    nav = account.holdings.sum() + account.cash
    current = account.holdings / nav
    ix = basket.index
    ti = pd.Index(sorted(set(ix) | set(ids[current > 1e-12])))
    gl = ids.get_indexer(ti)
    gj = risk["ids"].get_indexer(ti)
    if min(gj) < 0:
        raise ValueError("Missing covariance support for carried name")
    b = basket.reindex(ti).fillna(0).to_numpy()
    adv, vol, _, locked = execution
    alpha = np.zeros(len(ti))
    proof = {}
    if account.arm == PASSIVE:
        w = b
        status = "passive"
    else:
        if account.arm == MEAN:
            a0 = (scores.alpha_hgb_cardinal + scores.alpha_hgb_blend_cubic) * 0.5
        else:
            a0 = scores["alpha_" + AUX[account.arm]]
        assert a0.index.equals(ix) and np.isfinite(a0).all()
        alpha = a0.reindex(ti).fillna(0).to_numpy()
        model = CostModel(add_exchange_fees=True)
        duty, transfer = public_rates(day)
        base = (
            model.effective_commission_bp(day) + model.half_spread_bp + transfer
        ) / 1e4
        root, d = scaled(risk["root"][:, gj], risk["d"][gj], k)
        args = (
            b,
            current[gl],
            alpha,
            risk["h"][gj],
            risk["beta_style"][gj],
            root,
            d,
            np.nan_to_num(adv[gl], nan=0.0),
            np.nan_to_num(vol[gl], nan=0.0),
            nav,
            base,
            duty / 1e4,
        )
        kw = dict(outside=b == 0, locked=locked[gl])
        if account.arm == MEAN:
            w, status, proof = solve_consensus(
                *args, alpha_uncertainty=np.zeros(len(alpha)), **kw
            )
        else:
            w, status, proof = solve_guarded(*args, **kw)
    full = np.zeros(len(ids))
    if w is None:
        full = current.copy()
        status += "_retain_actual"
    else:
        full[gl] = w
    global_alpha = np.zeros(len(ids))
    global_alpha[gl] = alpha
    return full, status, proof, global_alpha


def step(account, ids, day, market, basket, inputs=None):
    over, intra, buy_allowed, sell_allowed, observed, missing = market
    prev_stock = account.holdings.sum()
    prior_cash = account.cash
    prev = prev_stock + prior_cash
    current = account.holdings / prev
    holding = account.holdings * over
    opening = holding.sum()
    open_nav = opening + prior_cash
    co = holding / open_nav
    missing_weight = account.holdings[missing].sum() / prev
    cash = prior_cash
    buy = sell = fees = 0.0
    plan = decision = book = None
    if inputs is not None:
        weights, status, proof, alpha, execution, risk, k, sk, stamp = inputs
        adv, vol, capacity, locked = execution
        frozen = (
            holding / open_nav
            if status.endswith("_retain_actual")
            else weights * prev * over / open_nav
        )
        diag = {}
        holding, cash, buys, sells, charges = execute_funded(
            holding,
            cash,
            frozen,
            buy_allowed,
            sell_allowed,
            capacity,
            adv,
            vol,
            day=day,
            model=CostModel(add_exchange_fees=True),
            diagnostics=diag,
        )
        buy = buys.sum()
        sell = sells.sum()
        fees = charges.sum()
        if risk is not None:
            ti = pd.Index(
                sorted(
                    set(basket.index)
                    | set(ids[account.holdings > 0])
                    | set(ids[holding > 0])
                    | set(ids[weights > 0])
                )
            )
            gl = ids.get_indexer(ti)
            rr = risk["ids"].get_indexer(ti)
            if min(rr) < 0:
                raise ValueError("Missing full-account postfill risk support")
            b = basket.reindex(ti).fillna(0).to_numpy()
            bo = b * over[gl]
            bo /= bo.sum()
            postnav = holding.sum() + cash
            post = holding[gl] / postnav
            a = weights[gl] - b
            actual = post - bo
            root = risk["root"][:, rr]
            d = risk["d"][rr]
            vf = float(np.square(root @ a).sum() + d @ a**2)
            post_vf = float(np.square(root @ actual).sum() + d @ actual**2)
            pcash = 1 - weights.sum()
            ecash = cash / postnav

            def exposures(v, c):
                return dict(
                    share=float((np.abs(v).sum() + c) / 2),
                    name=float(np.abs(v).max()),
                    beta_style=float(risk["beta_style"][rr] @ v),
                    industry=float(np.abs(risk["h"][rr].T @ v).max()),
                )

            p = exposures(a, pcash)
            e = exposures(actual, ecash)
            metrics = {}
            for label, var in [("planned", vf), ("postfill", post_vf)]:
                for name, scale in [
                    ("base_forecast_te", 1),
                    ("slow_forecast_te", sk),
                    ("forecast_te_used", k),
                ]:
                    metrics[label + "_" + name] = np.sqrt(252 * scale * var)
            decision = dict(
                trade_date=day,
                strategy=account.arm,
                status=status,
                risk_date=stamp,
                signal_date=stamp,
                model_fit_date=day[:4] + "-01-01" if account.arm != PASSIVE else "",
                effective_k=k,
                slow_k=sk,
                risk_multiplier=k,
                guarded_expected_cost=proof.get("expected_cost", np.nan),
                planned_cash=pcash,
                postfill_cash_weight=ecash,
                outside_weight=post[b == 0].sum(),
                postfill_stale_risk_weight=post[np.asarray(risk["stale"])[rr]].sum(),
                planned_turnover=np.abs(weights - current).sum() / 2,
                **metrics,
                **diag,
            )
            for key in p:
                decision["planned_whole_" + key] = p[key]
                decision["postfill_" + key] = e[key]
            for key in [
                "primal_residual",
                "dual_residual",
                "objective_gap",
                "objective_value",
                "economic_objective_gap",
                "cone_form",
                "initial_status",
                "numerical_retries",
            ]:
                decision["solver_" + key] = proof.get(key)
            for key, value in [
                ("used_risk", metrics["postfill_forecast_te_used"] > 0.008 + 1e-6),
                ("base_risk", metrics["postfill_base_forecast_te"] > 0.008 + 1e-6),
                ("whole_share", e["share"] > 0.05 + 1e-6),
                ("whole_name", e["name"] > 0.005 + 1e-6),
                ("whole_industry", e["industry"] > 0.02 + 1e-6),
                ("whole_beta", abs(e["beta_style"]) > 0.05 + 1e-6),
            ]:
                decision[key + "_breach"] = value
            plan = pd.DataFrame(
                dict(
                    trade_date=day,
                    strategy=account.arm,
                    security_id=ti,
                    benchmark_weight=b,
                    target_weight=weights[gl],
                    current_weight=current[gl],
                    benchmark_open_weight=bo,
                    current_open_weight=co[gl],
                    postfill_weight=post,
                    buy_cny=buys[gl],
                    sell_cny=sells[gl],
                    prior_nav_cny=prev,
                    prior_cash_cny=prior_cash,
                    postfill_nav_cny=postnav,
                    postfill_cash_cny=cash,
                    planned_cash=pcash,
                    postfill_cash_weight=ecash,
                    expected_alpha=alpha[gl],
                    outside=b == 0,
                    locked=locked[gl],
                    optimizer_lock_applies=account.arm != PASSIVE,
                    risk_stale=np.asarray(risk["stale"])[rr],
                    prior_adv_cny=adv[gl],
                    prior_volatility=vol[gl],
                    impact_daily_volatility=vol[gl],
                    execution_capacity_cny=capacity[gl],
                    buy_allowed=buy_allowed[gl],
                    sell_allowed=sell_allowed[gl],
                    risk_multiplier=k,
                    slow_k=sk,
                    overnight_factor=over[gl],
                    signal_date=stamp,
                    risk_date=stamp,
                    **metrics,
                )
            )
            if account.arm in AUX:
                mask = a != 0
                nonzero = a[mask]
                book_vf = float(
                    np.square(root[:, mask] @ nonzero).sum() + d[mask] @ nonzero**2
                )
                book = ReferenceBook(
                    day, AUX[account.arm], ti[mask], nonzero, book_vf, stamp
                )
    post_stock = holding.sum()
    account.holdings = holding * intra
    account.cash = cash
    close = account.holdings.sum()
    nav = close + cash
    daily = dict(
        trade_date=day,
        strategy=account.arm,
        nav=nav,
        net_return=nav / prev - 1,
        prior_stock_cny=prev_stock,
        prior_cash_cny=prior_cash,
        opening_stock_cny=opening,
        buy_cny=buy,
        sell_cny=sell,
        fees_cny=fees,
        post_trade_stock_cny=post_stock,
        post_trade_cash_cny=cash,
        close_stock_cny=close,
        overnight_pnl_cny=opening - prev_stock,
        intraday_pnl_cny=close - post_stock,
        turnover_one_way=(buy + sell) / prev / 2,
        cost_fraction=fees / prev,
        cash_weight=cash / nav,
        outside_weight=account.holdings[~ids.isin(basket.index)].sum() / nav,
        missing_held_return_weight=missing_weight,
    )
    return daily, decision, plan, book
