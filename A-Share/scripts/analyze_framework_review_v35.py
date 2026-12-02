"""Independent ledgers, continuous/annual results and conditional fragility tests."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, minimize

from quant_research.portfolio_cash_qp import solve_cash_allocation
from quant_research.research_review import (
    digest,
    validate_training_segments,
    verify_cached_bundle,
)
from fit_rich_factor_study import write_json
from research_framework_review_v35 import CFG, P, P32, load
import analyze_execution_operations as operations
from analyze_portfolio_execution_v34 import extra_case


def metrics(returns, elapsed_days, hurdle=0.0):
    r = np.asarray(returns, float)
    if r.ndim != 1 or not np.isfinite(r).all() or (r <= -1).any() or elapsed_days <= 0:
        raise ValueError("Invalid returns/calendar for performance metrics")
    wealth = np.r_[1, np.cumprod(1 + r)]
    dd = float((1 - wealth / np.maximum.accumulate(wealth)).max())
    cagr = float(wealth[-1] ** (365.25 / elapsed_days) - 1)
    excess = r - ((1 + hurdle) ** (1 / 252) - 1)
    sd = excess.std(ddof=1)
    return dict(
        sharpe=float(np.sqrt(252) * excess.mean() / sd) if sd > 0 else 0,
        cagr=cagr,
        max_drawdown=dd,
        calmar=cagr / dd if dd > 0 else None,
    )


def paired_interval(candidate, reference, block, draws, seed):
    a, b = np.asarray(candidate), np.asarray(reference)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not np.isfinite([a, b]).all()
        or len(a) < block
    ):
        raise ValueError("Paired bootstrap needs aligned finite daily returns")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        starts = rng.integers(0, len(a), size=int(np.ceil(len(a) / block)))
        ix = ((starts[:, None] + np.arange(block)) % len(a)).ravel()[: len(a)]
        x, y = a[ix], b[ix]
        values.append(
            np.sqrt(252) * (x.mean() / x.std(ddof=1) - y.mean() / y.std(ddof=1))
        )
    return np.quantile(values, [0.025, 0.975])


def independent_solver_oracle():
    """Small convex problems checked against a second solver, not return data."""
    rng = np.random.default_rng(CFG["inference"]["seed"])
    rows = []
    for case in range(30):
        n = 6
        mu = rng.normal(0.006, 0.01, n)
        beta = rng.uniform(0.4, 1.6, n)
        cov = 0.001 * np.outer(beta, beta) + np.diag(rng.uniform(0.0001, 0.002, n))
        gradient = rng.uniform(0, 0.0003, n)
        old = rng.dirichlet(np.ones(n)) * rng.uniform(0.1, 0.7)
        cap = rng.uniform(0.02, 0.2, n)
        upper = np.maximum(np.maximum(0, old - cap), np.minimum(0.3, old + cap))
        lower = np.maximum(0, old - cap)
        buying_cash = rng.uniform(0.02, 0.3)
        B, S = rng.uniform(0.001, 0.004, (2, n))
        out = solve_cash_allocation(
            mu,
            cov,
            gradient,
            old,
            capacity=cap,
            buying_cash=buying_cash,
            name_limit=np.full(n, 0.3),
            buy_cost=B,
            sell_cost=S,
        )
        # Independent smooth b/s formulation and SLSQP implementation.
        diagonal = 0.001 / np.maximum(cap, 0.002)

        def fun(x):
            w, buy, sell = np.split(x, 3)
            return (
                -mu @ w
                + 0.4 * w @ cov @ w
                + 4 * gradient @ w
                + B @ buy
                + S @ sell
                + diagonal @ (buy**2 + sell**2)
            )

        def jac(x):
            w, buy, sell = np.split(x, 3)
            return np.r_[
                -mu + 0.8 * cov @ w + 4 * gradient,
                B + 2 * diagonal * buy,
                S + 2 * diagonal * sell,
            ]

        eye = np.eye(n)
        equal = LinearConstraint(np.c_[eye, -eye, eye], old, old)
        total = LinearConstraint(np.r_[np.ones(n), np.zeros(2 * n)][None, :], 0, 1)
        cash = LinearConstraint(
            np.r_[np.zeros(n), np.ones(n), np.zeros(n)][None, :], 0, buying_cash
        )
        result = minimize(
            fun,
            np.r_[old, np.zeros(2 * n)],
            jac=jac,
            method="SLSQP",
            bounds=Bounds(
                np.r_[lower, np.zeros(2 * n)], np.r_[upper, np.full(2 * n, np.inf)]
            ),
            constraints=[equal, total, cash],
            options=dict(ftol=1e-12, maxiter=2000),
        )
        if not result.success or out.fallback:
            raise ValueError(f"Independent QP oracle did not solve case {case}")
        gap = abs(out.objective - result.fun)
        if gap > 2e-7:
            raise ValueError(f"QP objective disagrees with independent solver: {gap}")
        rows.append(
            dict(
                case=case,
                objective_gap=gap,
                max_weight_gap=float(abs(out.weights - result.x[:n]).max()),
            )
        )
    pd.DataFrame(rows).to_csv(P / "solver_oracle.csv", index=False)
    return rows


def run():
    if sys.flags.optimize:
        raise RuntimeError("Independent audits require Python assertions enabled")
    m = load(P / "runs/manifest.json")
    verify_cached_bundle(P / "runs", m)
    if (
        m["holdout_accessed"]
        or m["last_mark"] != "2024-12-31"
        or m["strategy_count"] != 18
    ):
        raise ValueError("Continuous replay does not match the registered scope")
    for entry, folder in [("exposure", "controller"), ("market_views", "inputs")]:
        receipt = load(P / folder / "manifest.json")
        frame = pd.read_parquet(P / folder / receipt[entry]["path"])
        validate_training_segments(frame.trade_date, receipt)
    operations.P, operations.POLICIES, operations.SPREAD_STUDY = (
        P,
        m["portfolios"],
        False,
    )
    design = pd.read_csv(P / "design.csv")
    tasks = [
        {**r, "variant": "v35", "expected_sessions": m["sessions"]}
        for r in design.to_dict("records")
    ]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        audits = list(pool.map(operations.audit_case, tasks))
        extras = list(pool.map(extra_case, [(P, r) for r in tasks]))
    result = pd.read_csv(P / "runs/summary.csv").merge(
        design, on="strategy", validate="one_to_one"
    )
    result = result.merge(pd.DataFrame(extras), on="strategy", validate="one_to_one")
    yearly, fragility, intervals, solver_rows = [], [], [], []
    daily = {}
    for row in result.itertuples():
        n = pd.read_parquet(P / "runs" / row.strategy / "nav.parquet")
        dates = pd.DatetimeIndex(n.trade_date)
        r = n["return"].to_numpy()
        expected = n.nav.to_numpy() / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1
        np.testing.assert_allclose(r, expected, atol=1e-14, rtol=0)
        elapsed = (dates[-1] - pd.Timestamp(m["first_mark"])).days
        stats = metrics(r, elapsed)
        for key in ["sharpe", "cagr", "calmar", "max_drawdown"]:
            np.testing.assert_allclose(
                stats[key], getattr(row, key), atol=1e-10, rtol=1e-10
            )
        daily[row.strategy] = (dates, r)
        orders = pd.read_parquet(P / "runs" / row.strategy / "orders.parquet")
        trade = pd.to_datetime(orders.trade_date)
        reference, submitted = pd.to_datetime(orders.reference_at), pd.to_datetime(
            orders.submitted_at
        )
        if not (
            (reference <= trade + pd.Timedelta(hours=14, minutes=45))
            & (reference >= trade)
            & (submitted == trade + pd.Timedelta(hours=14, minutes=49))
            & (reference <= submitted)
        ).all():
            raise ValueError(
                "A reference/order clock used future execution information"
            )
        buys = orders.side.eq("buy")
        if not (pd.to_datetime(orders.loc[buys, "signal_date"]) < trade[buys]).all():
            raise ValueError("Buy signal not strictly before execution")
        for year in sorted(set(dates.year)):
            ix = dates.year == year
            g = n.loc[ix]
            annual = metrics(r[ix], 366 if year % 4 == 0 else 365)
            yearly.append(
                dict(
                    strategy=row.strategy,
                    model=row.model,
                    allocation=row.allocation,
                    execution=row.execution,
                    year=year,
                    total_return=float(np.prod(1 + r[ix]) - 1),
                    **annual,
                    cash=float((g.cash / g.nav).mean()),
                    first_nav=float(g.nav.iloc[0]),
                )
            )
        stripped = r.copy()
        stripped[np.argsort(r, kind="stable")[-10:]] = 0
        fragility.append(
            dict(
                strategy=row.strategy,
                model=row.model,
                allocation=row.allocation,
                execution=row.execution,
                sharpe_zero_hurdle=stats["sharpe"],
                sharpe_fixed_2pct_hurdle=metrics(r, elapsed, 0.02)["sharpe"],
                sharpe_fixed_3pct_hurdle=metrics(r, elapsed, 0.03)["sharpe"],
                zero_best_10_days_cagr=metrics(stripped, elapsed)["cagr"],
                zero_best_10_days_sharpe=metrics(stripped, elapsed)["sharpe"],
                best_10_log_profit_share=float(
                    np.sort(np.log1p(r))[-10:].sum() / np.log1p(r).sum()
                ),
            )
        )
        if row.allocation != "reference":
            q = n.loc[n.qp_risk_source_date.notna()]
            accepted = q.loc[~q.qp_fallback.astype(bool)]
            solver_rows.append(
                dict(
                    strategy=row.strategy,
                    calls=len(q),
                    fallback=int(q.qp_fallback.sum()),
                    accepted_max_primal_residual=float(
                        accepted.qp_primal_residual.max()
                    ),
                    accepted_max_dual_residual_in_return_units=float(
                        accepted.qp_dual_residual.max() / 10000
                    ),
                    retries=int(q.qp_retries.sum()),
                )
            )
        # Old engine behavior must remain unchanged when all new switches are off.
        if row.model == "xgb_final" and row.allocation == row.execution == "reference":
            old = pd.read_parquet(P32 / "walkforward/runs/walk_framework/nav.parquet")
            np.testing.assert_array_equal(n.nav.to_numpy(), old.nav.to_numpy())
    inference = CFG["inference"]
    for model in CFG["models"]:
        refdates, ref = daily[f"v35_{model}__reference_volume_impact"]
        for alloc in ["joint_cash", "joint_sticky"]:
            dates, r = daily[f"v35_{model}__{alloc}_volume_impact"]
            if not dates.equals(refdates):
                raise ValueError("Unpaired bootstrap dates")
            for block in inference["bootstrap_block_days"]:
                lo, hi = paired_interval(
                    r, ref, block, inference["bootstrap_draws"], inference["seed"]
                )
                intervals.append(
                    dict(
                        model=model,
                        allocation=alloc,
                        block=block,
                        lower=lo,
                        upper=hi,
                        point_delta=metrics(r, (dates[-1] - dates[0]).days)["sharpe"]
                        - metrics(ref, (dates[-1] - dates[0]).days)["sharpe"],
                        conditional=True,
                    )
                )
    oracle = independent_solver_oracle()
    result.to_csv(P / "all_results.csv", index=False)
    pd.DataFrame(audits).to_csv(P / "execution_audits.csv", index=False)
    pd.DataFrame(yearly).to_csv(P / "calendar_year_results.csv", index=False)
    pd.DataFrame(fragility).to_csv(P / "fragility.csv", index=False)
    pd.DataFrame(intervals).to_csv(P / "paired_uncertainty.csv", index=False)
    pd.DataFrame(solver_rows).to_csv(P / "solver_diagnostics.csv", index=False)
    write_json(
        P / "execution_audit.json",
        dict(
            holdout_accessed=False,
            replays=len(result),
            orders=sum(r["orders"] for r in audits),
            fills=sum(r["fills"] for r in audits),
            sessions=m["sessions"],
            original_continuous_reference_exact=True,
            oracle_cases=len(oracle),
            maximum_oracle_objective_gap=max(r["objective_gap"] for r in oracle),
            qp_calls=sum(r["calls"] for r in solver_rows),
            qp_fallbacks=sum(r["fallback"] for r in solver_rows),
            registered_plan_sha256=digest(P / "registered_plan.json"),
            source_sha256=digest(Path(__file__)),
            inference="All intervals condition on prior historical selection. Calendar years are disjoint but not independent experimental replications.",
            fragility="Fixed 2/3 percent opportunity-cost hurdles, zero cash yield, and ex-post removal of best ten days are diagnostics only, not alternate realized strategies.",
        ),
    )
    print(
        "Continuous-account independent audits passed", len(result), "cases", flush=True
    )


if __name__ == "__main__":
    run()
