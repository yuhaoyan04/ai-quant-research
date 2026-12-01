"""Independent cash/fees/impact audit and paired five-fold allocation results."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.experiment_registry import sha256_file as sha
from research_portfolio_execution_v34 import CFG, P, PARENT
from fit_rich_factor_study import write_json
import analyze_execution_operations as operations


def canonical_root(year):
    retry = P / "numerical_retry_audit.json"
    affected = set()
    if retry.exists():
        affected = {r[0] for r in json.loads(retry.read_text())["affected_cases"]}
    return (
        P
        / f"fold_{year}"
        / ("backtest_uniform_solver" if year in affected else "backtest")
    )


def extra_case(task):
    root, row = task
    name = row["strategy"]
    policy = json.loads((root / "runs/manifest.json").read_text())["portfolios"][name]
    nav = pd.read_parquet(root / "runs" / name / "nav.parquet")
    fills = pd.read_parquet(root / "runs" / name / "fills.parquet")
    orders = pd.read_parquet(root / "runs" / name / "orders.parquet")
    positions = pd.read_parquet(root / "runs" / name / "positions.parquet")
    nav.trade_date = pd.to_datetime(nav.trade_date)
    outcome = dict(
        strategy=name,
        qp_calls=0,
        qp_fallbacks=0,
        qp_retries=0,
        max_qp_primal_residual=0.0,
        max_qp_dual_residual=0.0,
    )
    if row["allocation"] != "reference":
        assert "qp_retries" in nav
        q = nav.loc[nav.qp_risk_source_date.notna()].copy()
        source = pd.to_datetime(q.qp_risk_source_date)
        assert (source < pd.to_datetime(q.trade_date)).all()
        assert q.qp_exposure.between(0, 1 + 2e-6).all()
        if row["allocation"] in ["joint_cash", "joint_sticky"]:
            assert (
                q.qp_intended_buy_fraction <= q.qp_available_buy_fraction + 2e-6
            ).all()
        else:
            np.testing.assert_allclose(q.qp_exposure, 1, atol=1e-6, rtol=0)
        outcome.update(
            qp_calls=len(q),
            qp_fallbacks=int(q.qp_fallback.sum()),
            qp_retries=int(q.qp_retries.sum()),
            max_qp_primal_residual=float(q.qp_primal_residual.max()),
            max_qp_dual_residual=float(q.qp_dual_residual.max()),
        )
    o = orders.set_index("order_id")
    r = fills.order_id.map(o.reference_price)
    executed = (fills.filled_shares * r).sum()
    wanted = (orders.requested_shares * orders.reference_price).sum()
    outcome["value_fill_fraction"] = float(executed / wanted) if wanted else 0.0
    assert 0 <= outcome["value_fill_fraction"] <= 1 + 1e-10
    outcome["volume_weighted_impact_bps"] = float(
        (fills.market_impact_bps * fills.notional).sum() / fills.notional.sum()
    )
    outcome["traded_cost_bps"] = float(
        10000 * (fills.fees.sum() + fills.modeled_slippage.sum()) / fills.notional.sum()
    )
    weights = (
        positions.groupby("trade_date")
        .weight.max()
        .reindex(nav.trade_date, fill_value=0)
    )
    outcome["maximum_account_name_weight"] = float(weights.max())
    outcome["fraction_days_name_over_2pct"] = float(weights.gt(0.02 + 1e-6).mean())
    effective = positions.groupby("trade_date").weight.apply(
        lambda w: float(w.sum() ** 2 / (w * w).sum()) if (w * w).sum() else 0
    )
    outcome["mean_effective_holdings"] = float(
        effective.reindex(nav.trade_date, fill_value=0).mean()
    )
    # Separate modeled impact from reference-to-window market movement.
    outcome["reference_market_move"] = float(fills.market_move.sum())
    outcome["modeled_slippage_total"] = float(fills.modeled_slippage.sum())
    return outcome


def run():
    tables = []
    audits = []
    diagnostics = []
    for year in CFG["folds"]:
        root = canonical_root(year)
        m = json.loads((root / "runs/manifest.json").read_text())
        assert not m["holdout_accessed"] and m["last_mark"] == "2024-12-31"
        for name, digest in m["files"].items():
            assert sha(root / "runs" / name) == digest
        operations.P = root
        operations.POLICIES = m["portfolios"]
        operations.SPREAD_STUDY = False
        design = pd.read_csv(root / "design.csv")
        rows = [
            {**r, "variant": "v34", "expected_sessions": m["sessions"]}
            for r in design.to_dict("records")
        ]
        with ProcessPoolExecutor(
            max_workers=8, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            audits += list(pool.map(operations.audit_case, rows))
            diagnostics += list(pool.map(extra_case, [(root, r) for r in rows]))
        result = pd.read_csv(root / "runs/summary.csv").merge(
            design, on="strategy", validate="one_to_one"
        )
        result["fold"] = year
        tables.append(result)
        for model in CFG["models"]:
            new = root / "runs" / f"v34_{year}_{model}__reference_reference"
            old = (
                PARENT / f"fold_{year}/backtest/runs" / f"v32_{year}_{model}__framework"
            )
            for name in ["nav", "positions", "fills", "orders", "sleeves"]:
                a = pd.read_parquet(old / f"{name}.parquet")
                b = pd.read_parquet(new / f"{name}.parquet")
                cols = [c for c in a if c != "strategy"]
                pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
        print("v34 independent audit and reference invariance", year, flush=True)
    result = pd.concat(tables, ignore_index=True).merge(
        pd.DataFrame(diagnostics), on="strategy", validate="one_to_one"
    )
    assert len(result) == 120
    result.to_csv(P / "all_results.csv", index=False)
    pd.DataFrame(audits).to_csv(P / "execution_audits.csv", index=False)
    result.groupby(["model", "allocation", "execution"])[
        [
            "sharpe",
            "cagr",
            "calmar",
            "max_drawdown",
            "annual_gross_turnover",
            "mean_cash_weight",
            "mean_holdings",
            "mean_effective_holdings",
            "value_fill_fraction",
            "volume_weighted_impact_bps",
        ]
    ].agg(["median", "min", "max"]).to_csv(P / "summary.csv")
    pairs = []
    for model in CFG["models"]:
        for execution in CFG["execution_scenarios"]:
            base = result.loc[
                result.model.eq(model)
                & result.execution.eq(execution)
                & result.allocation.eq("reference")
            ].set_index("fold")
            for allocation, g in result.loc[
                result.model.eq(model) & result.execution.eq(execution)
            ].groupby("allocation"):
                d = g.set_index("fold").sharpe - base.sharpe
                pairs.append(
                    dict(
                        model=model,
                        execution=execution,
                        allocation=allocation,
                        median_delta=float(d.median()),
                        min_delta=float(d.min()),
                        max_delta=float(d.max()),
                        better_folds=int(d.gt(0).sum()),
                    )
                )
    pd.DataFrame(pairs).to_csv(P / "paired.csv", index=False)
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            replays=len(result),
            reference_invariance=True,
            orders=sum(r["orders"] for r in audits),
            fills=sum(r["fills"] for r in audits),
            qp_calls=int(result.qp_calls.sum()),
            qp_fallbacks=int(result.qp_fallbacks.sum()),
            qp_retries=int(result.qp_retries.sum()),
            maximum_primal_residual=float(result.max_qp_primal_residual.max()),
            five_folds_overlap=True,
            multiwindow_historical_replay=False,
        ),
    )


if __name__ == "__main__":
    run()
