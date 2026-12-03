"""Independently replay signed inventory, restricted proceeds, borrowing and NAV."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import json
import numpy as np
import pandas as pd
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from quant_research.intraday_backtest import money, dec
from quant_research.listing_status import read_listing_notices, restrictions_at
from fit_rich_factor_study import write_json
from analyze_execution_operations import reference_fees
from analyze_framework_review_v35 import metrics
from research_portfolio_decisions_v45 import P, ROOT, CFG


def audit_case(task):
    label, model, variant = task
    folder = P / label / f"{model}__{variant}"
    spec = CFG["variants"][variant]
    receipt = json.loads((folder / "receipt.json").read_text())
    verify_cached_bundle(folder, receipt)
    n = pd.read_parquet(folder / "nav.parquet")
    f = pd.read_parquet(folder / "fills.parquet")
    p = pd.read_parquet(folder / "positions.parquet")
    a = pd.read_parquet(folder / "actions.parquet")
    b = pd.read_parquet(folder / "borrow.parquet")
    plans = pd.read_parquet(folder / "plans.parquet")
    for frame in [n, f, p, a, b, plans]:
        if not frame.empty:
            frame.trade_date = pd.to_datetime(frame.trade_date)
    if not n.trade_date.is_monotonic_increasing or n.trade_date.max() >= pd.Timestamp(
        "2025-01-01"
    ):
        raise ValueError("Unsafe account clock")
    if n.cash.lt(-0.001).any() or n.nav.le(0).any():
        raise ValueError("Negative cash or insolvent account")
    np.testing.assert_allclose(
        n.nav, n.cash + n.long_value - n.short_liability, atol=0.02, rtol=0
    )
    np.testing.assert_allclose(
        n.free_cash,
        n.cash - n.restricted_proceeds - spec["margin"] * n.short_liability,
        atol=0.02,
        rtol=0,
    )
    np.testing.assert_allclose(
        n["return"], n.nav / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1, atol=1e-14, rtol=0
    )
    long = (
        p.loc[p.shares.gt(0)]
        .groupby("trade_date")
        .value.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    short = (
        -p.loc[p.shares.lt(0)]
        .groupby("trade_date")
        .value.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    np.testing.assert_allclose(n.long_value, long, atol=0.02, rtol=0)
    np.testing.assert_allclose(n.short_liability, short, atol=0.02, rtol=0)
    locked = (
        p.groupby("trade_date")
        .restricted.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    np.testing.assert_allclose(n.restricted_proceeds, locked, atol=0.02, rtol=0)
    if p.loc[p.shares.gt(0), "restricted"].gt(0.00001).any():
        raise ValueError("Restricted proceeds assigned to a long")
    if not pd.to_datetime(f.signal_date).lt(f.trade_date).all():
        raise ValueError("Future model signal")
    origin = pd.to_datetime(f.intent_origin_date)
    if not origin.le(pd.to_datetime(f.signal_date)).all():
        raise ValueError("Wrong pending-intent source")
    calendar = pd.DatetimeIndex(n.trade_date)
    ages = (
        calendar.searchsorted(f.trade_date)
        - calendar.searchsorted(origin, side="right")
        + 1
    )
    if not ((ages >= 1) & (ages <= 5)).all():
        raise ValueError("Stale or future pending target")
    increasing = f.kind.isin(["long_buy", "short_open"])
    if f.loc[increasing, "free_cash_after"].lt(-0.00501).any():
        raise ValueError("New risk used restricted proceeds or missing margin")
    np.testing.assert_array_equal(
        f.new_shares, f.old_shares + np.where(f.side.eq("buy"), f.shares, -f.shares)
    )
    inv = f.old_shares.abs().to_numpy().copy()
    inv[f.kind.eq("short_open")] = -1
    ff = f.rename(
        columns=dict(
            shares="filled_shares",
            fee="fees",
            stamp="stamp_tax",
            transfer="transfer_fee",
            fee_children="fee_child_count",
        )
    )
    reference_fees(ff, inv)
    np.testing.assert_allclose(
        f.notional, np.round(f.fill_price * f.shares, 2), atol=0.011, rtol=0
    )
    if spec["strict"]:
        if (
            spec["execution"] == "strict"
            and not f.cumulative_volume.le(0.05 * f.window_volume).all()
        ):
            raise ValueError("Exceeded true window participation")
        shortopen = f.kind.eq("short_open")
        if (
            not f.loc[shortopen, "fill_price"]
            .ge(f.loc[shortopen, "reference_price"] - 1e-10)
            .all()
        ):
            raise ValueError("Short limit-reference proxy violated")
        expected = (
            10000
            * 0.5
            * (2 / 3)
            * f.sigma.to_numpy()
            * np.sqrt(f.shares.to_numpy() * f.base_price.to_numpy() / f.adv.to_numpy())
        )
        # Multiple same-name reversal orders share the actual impact interval.
        used = f.cumulative_volume.to_numpy() - f.shares.to_numpy()
        expected = (
            10000
            * 0.5
            * f.sigma.to_numpy()
            * (2 / 3)
            * ((used + f.shares.to_numpy()) ** 1.5 - used**1.5)
            / f.shares.to_numpy()
            * np.sqrt(f.base_price.to_numpy() / f.adv.to_numpy())
        )
        base = np.maximum(1, np.floor(0.05 * f.window_volume.to_numpy()))
        before = np.maximum(0, used - base)
        after = np.maximum(0, f.cumulative_volume.to_numpy() - base)
        expected += (
            8
            * (2 / 3)
            * (after * np.sqrt(after / base) - before * np.sqrt(before / base))
            / f.shares.to_numpy()
        )
        np.testing.assert_allclose(f.impact_bps, expected, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(
            f.spread_bps, np.maximum(2, 50 / f.base_price), atol=1e-10, rtol=1e-12
        )
        sign = np.where(f.side.eq("buy"), 1, -1)
        theoretical = f.base_price * (
            1 + sign * (f.spread_bps + f.impact_bps + f.st_exit_discount_bps) / 10000
        )
        rounding = sign * (f.fill_price - theoretical)
        if not ((rounding >= -1e-10) & (rounding <= 0.010001 / f.shares + 1e-10)).all():
            raise ValueError("Incorrect signed execution price")
    else:
        np.testing.assert_allclose(f.fill_price, f.base_price, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        b.prior_short_value,
        np.r_[0, n.short_liability.to_numpy()[:-1]],
        atol=0.02,
        rtol=0,
    )
    days = n.trade_date.diff().dt.days.fillna(0).to_numpy()
    expected_fee = [
        float(money(dec(value * spec["borrow_rate"] * day / 365)))
        for value, day in zip(b.prior_short_value, days)
    ]
    np.testing.assert_allclose(n.borrow_fee, expected_fee, atol=0.001, rtol=0)
    np.testing.assert_array_equal(b.calendar_days, days)
    fgroups = {day: g for day, g in f.groupby("trade_date", sort=False)}
    agroups = (
        {} if a.empty else {day: g for day, g in a.groupby("trade_date", sort=False)}
    )
    pgroups = {day: g for day, g in p.groupby("trade_date", sort=False)}
    inventory = {}
    restricted = {}
    cash = 1e8
    for row in n.itertuples():
        cash -= row.borrow_fee
        for action in (
            agroups.get(row.trade_date, []).itertuples()
            if row.trade_date in agroups
            else []
        ):
            if inventory.get(action.security_id, 0) != action.old_shares:
                raise ValueError("Corporate action inventory differs")
            inventory[action.security_id] = action.new_shares
            cash += action.cash_delta
            expected_cash = float(
                money(
                    dec(
                        action.old_shares * round(action.old_price, 2)
                        - action.new_shares * round(action.reference_price, 2)
                    )
                )
            )
            if abs(expected_cash - action.cash_delta) > 0.001:
                raise ValueError("Action changed value for free")
            if not action.new_shares:
                inventory.pop(action.security_id)
                restricted.pop(action.security_id, None)
        available = {sid: abs(q) for sid, q in inventory.items()}
        for fill in (
            fgroups.get(row.trade_date, []).itertuples()
            if row.trade_date in fgroups
            else []
        ):
            sid = fill.security_id
            old = inventory.get(sid, 0)
            if old != fill.old_shares:
                raise ValueError("Fill starts from wrong signed inventory")
            if fill.kind in ["long_sell", "cover"]:
                if fill.shares > available.get(sid, 0):
                    raise ValueError("T+1/available inventory violation")
                available[sid] -= fill.shares
            if fill.kind == "short_open":
                restricted[sid] = restricted.get(sid, 0) + fill.notional
            elif fill.kind == "cover":
                if old >= 0:
                    raise ValueError("Cover without short")
                restricted[sid] = restricted.get(sid, 0) * (-old - fill.shares) / (-old)
                if not fill.new_shares:
                    restricted.pop(sid, None)
            elif fill.kind == "long_sell" and old <= 0:
                raise ValueError("Sold nonexistent long")
            elif fill.kind == "long_buy" and old < 0:
                raise ValueError("Long buy failed to cover first")
            inventory[sid] = fill.new_shares
            if not fill.new_shares:
                inventory.pop(sid)
            cash += (-fill.notional if fill.side == "buy" else fill.notional) - fill.fee
            if abs(cash - fill.cash_after) > 0.03:
                raise ValueError("Fill cash does not reconcile")
        end = pgroups.get(row.trade_date)
        observed = {} if end is None else dict(zip(end.security_id, end.shares))
        if inventory != observed:
            raise ValueError("Daily signed holdings differ from replay")
        if (
            abs(cash - row.cash) > 0.03
            or abs(sum(restricted.values()) - row.restricted_proceeds) > 0.03
        ):
            raise ValueError("Cash/locked proceeds not conserved")
    contribution = pd.DataFrame(
        {
            "trade_date": n.trade_date,
            "long_pnl": n.long_value.diff().fillna(n.long_value),
            "short_pnl": -n.short_liability.diff().fillna(n.short_liability),
        }
    )
    for kinds, col in [
        (["long_sell", "long_buy"], "long_pnl"),
        (["short_open", "cover"], "short_pnl"),
    ]:
        g = (
            f.loc[f.kind.isin(kinds)]
            .assign(flow=lambda x: np.where(x.side.eq("sell"), x.notional, -x.notional))
            .groupby("trade_date")
            .flow.sum()
        )
        contribution[col] += g.reindex(n.trade_date, fill_value=0).to_numpy()
    if not a.empty:
        for positive, col in [(True, "long_pnl"), (False, "short_pnl")]:
            g = (
                a.loc[a.old_shares.gt(0).eq(positive)]
                .groupby("trade_date")
                .cash_delta.sum()
            )
            contribution[col] += g.reindex(n.trade_date, fill_value=0).to_numpy()
    expected_pnl = n.nav.to_numpy() - np.r_[1e8, n.nav.to_numpy()[:-1]]
    np.testing.assert_allclose(
        contribution.long_pnl + contribution.short_pnl - n.fees - n.borrow_fee,
        expected_pnl,
        atol=0.03,
        rtol=0,
    )
    contribution.to_parquet(folder / "audited_pnl_contributions.parquet", index=False)
    last = n.trade_date.iloc[-1]
    restrictions = restrictions_at(
        read_listing_notices(
            ROOT
            / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
            last.date(),
        ),
        last.date(),
    )
    unresolved = p.loc[
        p.trade_date.eq(last) & p.shares.lt(0) & p.security_id.isin(restrictions.closed)
    ]
    if len(unresolved) != int(n.unresolved_closed_shorts.iloc[-1]):
        raise ValueError("Missing terminal short obligation")
    prior_nav = np.r_[1e8, n.nav.to_numpy()[:-1]]
    stat = metrics(
        n["return"].to_numpy(), (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days
    )
    for key, value in stat.items():
        np.testing.assert_allclose(
            value, receipt["result"][key], atol=1e-10, rtol=1e-10
        )
    return {
        **receipt["result"],
        **stat,
        "fold": label,
        "terminal_unresolved_short_value": float(-unresolved.value.sum()),
        "terminal_unresolved_short_weight": float(
            -unresolved.value.sum() / n.nav.iloc[-1]
        ),
        "terminal_unresolved_short_names": ",".join(unresolved.security_id),
        "max_abs_net": float(n.net_exposure.abs().max()),
        "max_gross": float(n.gross_exposure.max()),
        "mean_free_cash_weight": float((n.free_cash / n.nav).mean()),
        "annual_long_contribution": float(
            (contribution.long_pnl / prior_nav).mean() * 252
        ),
        "annual_short_contribution": float(
            (contribution.short_pnl / prior_nav).mean() * 252
        ),
        "annual_fee_drag": float((n.fees / prior_nav).mean() * 252),
        "annual_borrow_drag": float((n.borrow_fee / prior_nav).mean() * 252),
    }


def cached_audit(task):
    label, model, variant = task
    folder = P / label / f"{model}__{variant}"
    output = folder / "audited_case.json"
    source = digest(Path(__file__))
    receipt_sha = digest(folder / "receipt.json")
    if output.exists():
        old = json.loads(output.read_text())
        if (
            old["analysis_source_sha256"] == source
            and old["strategy_receipt_sha256"] == receipt_sha
        ):
            verify_cached_bundle(
                folder, json.loads((folder / "receipt.json").read_text())
            )
            checked_file(
                folder / "audited_pnl_contributions.parquet", old["pnl_sha256"]
            )
            return old["result"]
    result = audit_case(task)
    result.update(audit_planning(folder, variant))
    write_json(
        output,
        dict(
            analysis_source_sha256=source,
            strategy_receipt_sha256=receipt_sha,
            pnl_sha256=digest(folder / "audited_pnl_contributions.parquet"),
            result=result,
        ),
    )
    return result


def audit_planning(folder, variant):
    spec = CFG["variants"][variant]
    x = pd.read_parquet(folder / "allocations.parquet")
    for key in ["trade_date", "signal_date", "forecast_source", "alpha_origin_date"]:
        x[key] = pd.to_datetime(x[key])
    if (
        x.trade_date.max() >= pd.Timestamp("2025-01-01")
        or not x.signal_date.lt(x.trade_date).all()
    ):
        raise ValueError("Unsafe planner clock")
    if not (x.forecast_source.isna() | x.forecast_source.le(x.signal_date)).all():
        raise ValueError("Future tail volume entered allocation")
    if not x.alpha_origin_date.le(x.signal_date).all():
        raise ValueError("Future forecast vintage")
    if not x.target_weight.ge(-1e-9).all():
        raise ValueError("Short weight in long-only optimizer")
    if not x.remaining_sessions.between(1, 5).all():
        raise ValueError("Expired alpha used")
    if spec["policy"] == "qp":
        upper = x.name_upper.to_numpy()
        if spec["capacity"]:
            lower = np.maximum(0, x.old_weight - x.capacity_weight)
            ceiling = np.maximum(
                lower, np.minimum(upper, x.old_weight + x.capacity_weight)
            )
            if not (
                x.target_weight.ge(lower - 2e-7) & x.target_weight.le(ceiling + 2e-7)
            ).all():
                raise ValueError("Forecast capacity violated")
        sums = x.groupby(["trade_date", "sleeve"]).target_weight.sum()
        if not np.isfinite(sums).all():
            raise ValueError("Invalid planned budget")
    grouped = x.groupby(["trade_date", "security_id"], sort=False).agg(
        target=("target_weight", "sum"),
        old=("old_weight", "sum"),
        cap=("capacity_weight", "max"),
    )
    net = (grouped.target - grouped.old).abs()
    net_capacity_exceedance = net.gt(grouped.cap + 1e-6)
    net_capacity_exceedance_fraction = (
        float(net_capacity_exceedance.mean()) if spec["capacity"] else 0.0
    )
    # This is an explicit diagnostic, not a raw-bar fill violation: separate
    # sleeves' local forecast limits need not imply an account-level net limit.
    model = folder.name.split("__")[0]
    label = folder.parent.name
    source = (
        ROOT
        / f"data/processed/a_share_advanced_pipeline_v37/{label}/scores/scores.parquet"
    )
    sample = x.iloc[np.linspace(0, len(x) - 1, min(160, len(x)), dtype=int)].copy()
    original = pd.read_parquet(
        source, columns=["security_id", "trade_date", f"{model}_curve_raw_score"]
    )
    original.trade_date = pd.to_datetime(original.trade_date)
    sample = sample.merge(
        original.rename(columns={"trade_date": "alpha_origin_date"}),
        on=["security_id", "alpha_origin_date"],
        how="left",
        validate="many_to_one",
    )
    values = sample[f"{model}_curve_raw_score"].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Missing frozen alpha vintage")
    rho = sample.rho.to_numpy()
    ages = 5 - sample.remaining_sessions.to_numpy()
    expected = values * np.array(
        [
            np.sum(r ** np.arange(a, 5)) / np.sum(r ** np.arange(5))
            for r, a in zip(rho, ages)
        ]
    )
    np.testing.assert_allclose(sample.mu5, expected, atol=1e-12, rtol=1e-12)
    n = pd.read_parquet(folder / "nav.parquet")
    positions = pd.read_parquet(folder / "positions.parquet")
    if (
        positions.shares.lt(0).any()
        or n.short_liability.ne(0).any()
        or n.borrow_fee.ne(0).any()
    ):
        raise ValueError("Short account leakage")
    p = pd.read_parquet(folder / "plans.parquet")
    counts = positions.groupby("trade_date").security_id.size()
    stock_value = positions.groupby("trade_date").value.transform("sum")
    concentration = (
        positions.assign(w=positions.value / stock_value)
        .groupby("trade_date")
        .w.agg(lambda a: float((a * a).sum()))
    )

    return dict(
        solver_fallbacks=int(p.solver_fallbacks.sum()),
        solver_retries=int(p.solver_retries.sum()),
        planner_calls=int(p.replanned_sleeves.sum()),
        max_solver_residual=float(p.residual.max()),
        mean_names=float(counts.mean()),
        mean_effective_names=float((1 / concentration).mean()),
        mean_planned_budget=float(p.planned_budget.iloc[20:].mean()),
        forecast_fallback_fraction=float(x.forecast_fallback.mean()),
        planned_decisions=len(x),
        forecast_net_capacity_exceedance_fraction=net_capacity_exceedance_fraction,
    )


def audit_inputs():
    persistence = json.loads((P / "inputs/persistence.json").read_text())
    base = ROOT / "data/processed/a_share_final_multifold_v32/inputs"
    checked_file(base / "manifest.json", persistence["input_manifest_sha256"])
    m = json.loads((base / "manifest.json").read_text())
    for name in ["context.npz", "keys.parquet", "rankx.npy"]:
        checked_file(base / name, m["files"][name])
    for folder, sha in persistence["oof_sources"].items():
        checked_file(ROOT / folder / "manifest.json", sha)
        record = json.loads((ROOT / folder / "manifest.json").read_text())
        verify_cached_bundle(ROOT / folder, record)
        if record["last_label_known"] >= record["training_cutoff_exclusive"]:
            raise ValueError("OOF maturity violated")
    if persistence["latest_signal"] >= "2020-01-01":
        raise ValueError("Research period used to fit persistence")
    checks = []
    for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]:
        folder = P / "inputs" / label
        record = json.loads((folder / "manifest.json").read_text())
        verify_cached_bundle(folder, record)
        rawpath = (
            ROOT
            / f"data/processed/a_share_invested_budget_v39/{label}/market/market.parquet"
        )
        checked_file(rawpath, record["source_file_sha256"])
        forecast = pd.read_parquet(folder / "liquidity.parquet")
        if not (
            forecast.forecast_source.isna()
            | forecast.forecast_source.lt(forecast.trade_date)
        ).all():
            raise ValueError("Nonlagged window")
        valid = forecast.loc[forecast.forecast_mean.notna()]
        sample = valid.iloc[np.linspace(0, len(valid) - 1, 40, dtype=int)]
        raw = pd.read_parquet(
            rawpath, columns=["security_id", "trade_date", "shares", "trades_valid"]
        )
        raw = raw.loc[raw.security_id.isin(sample.security_id)]
        groups = {
            sid: g.sort_values("trade_date")
            for sid, g in raw.groupby("security_id", sort=False)
        }
        for row in sample.itertuples(index=False):
            history = groups[row.security_id]
            past = history.loc[history.trade_date.lt(row.trade_date)].tail(20)
            values = (
                past.shares.where(past.trades_valid & past.shares.ge(0), 0)
                .fillna(0)
                .to_numpy()
            )
            if len(values) < 5:
                raise ValueError("Insufficient liquidity history")
            np.testing.assert_allclose(
                [row.forecast_mean, row.forecast_low],
                [values.mean(), np.quantile(values, 0.2)],
                atol=1e-5,
                rtol=1e-10,
            )
        checks.append(
            dict(
                batch=label,
                reconstructed_forecasts=len(sample),
                source_sha256=record["source_file_sha256"],
            )
        )
    write_json(
        P / "input_audit.json",
        dict(
            holdout_accessed=False,
            training_persistence_end_exclusive="2020-01-01",
            independent_rolling_forecast_checks=checks,
            source_sha256=digest(Path(__file__)),
        ),
    )


def mechanisms(frame):
    annual = []
    costs = []
    for row in frame.itertuples(index=False):
        if row.fold != "continuous":
            continue
        folder = (
            ROOT / CFG["reference"] / f"continuous/{row.model}__strict_long"
            if row.variant == "buffer_reference"
            else P / f"continuous/{row.model}__{row.variant}"
        )
        nav = pd.read_parquet(folder / "nav.parquet")
        nav.trade_date = pd.to_datetime(nav.trade_date)
        previous = np.r_[1e8, nav.nav.to_numpy()[:-1]]
        fee = float((nav.fees / previous).mean() * 252)
        slip = float((nav.slippage / previous).mean() * 252)
        net = float(nav["return"].mean() * 252)
        gross = float(row.annual_long_contribution) + slip
        np.testing.assert_allclose(gross - fee - slip, net, atol=1e-10, rtol=0)
        costs.append(
            dict(
                model=row.model,
                variant=row.variant,
                annual_gross_accounting_contribution=gross,
                annual_slippage_drag=slip,
                annual_fee_drag=fee,
                annual_arithmetic_net_return=net,
                not_counterfactual_execution=True,
            )
        )
        for year, g in nav.groupby(nav.trade_date.dt.year):
            annual.append(
                dict(
                    model=row.model,
                    variant=row.variant,
                    year=int(year),
                    net_return=float((1 + g["return"]).prod() - 1),
                    mean_stock_exposure=float(g.gross_exposure.mean()),
                    turnover=float(g.turnover.sum()),
                )
            )
    pd.DataFrame(annual).to_csv(P / "annual_results.csv", index=False)
    pd.DataFrame(costs).to_csv(P / "cost_bridge.csv", index=False)


def run(completed_only=False):
    import multiprocessing

    plan = json.loads((P / "registered_plan.json").read_text())
    for name, sha in plan["sources"].items():
        checked_file(ROOT / name, sha)
    tasks = [
        (label, m, v)
        for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]
        for m in CFG["models"]
        for v in CFG["variants"]
    ]
    if not completed_only:
        audit_inputs()
    if completed_only:
        tasks = [
            task
            for task in tasks
            if (P / task[0] / f"{task[1]}__{task[2]}/receipt.json").exists()
        ]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        frame = pd.DataFrame(list(pool.map(cached_audit, tasks)))
    if completed_only:
        print("Audited completed portfolio cases:", len(frame), flush=True)
        return
    if len(frame) != 60:
        raise ValueError("Incomplete registered matrix")
    parent = ROOT / CFG["reference"]
    parent_audit = json.loads((parent / "audit.json").read_text())
    for name, sha in parent_audit["files"].items():
        checked_file(parent / name, sha)
    references = pd.read_csv(parent / "all_results.csv")
    references = references.loc[references.variant.eq("strict_long")].copy()
    references["variant"] = "buffer_reference"
    if len(references) != 12:
        raise ValueError("Missing frozen references")
    all_results = pd.concat([references, frame], ignore_index=True)
    all_results.to_csv(P / "all_results.csv", index=False)
    all_results.loc[all_results.fold.eq("continuous")].to_csv(
        P / "continuous_results.csv", index=False
    )
    all_results.loc[~all_results.fold.eq("continuous")].to_csv(
        P / "static_results.csv", index=False
    )
    paired = []
    for model in CFG["models"]:
        base = references.loc[
            references.model.eq(model) & ~references.fold.eq("continuous")
        ].set_index("fold")
        for variant in CFG["variants"]:
            arm = frame.loc[
                frame.model.eq(model)
                & frame.variant.eq(variant)
                & ~frame.fold.eq("continuous")
            ].set_index("fold")
            delta = arm.sharpe - base.sharpe
            paired.append(
                dict(
                    model=model,
                    variant=variant,
                    median_delta_sharpe=float(delta.median()),
                    min_delta=float(delta.min()),
                    max_delta=float(delta.max()),
                    better_folds=int(delta.gt(0).sum()),
                    median_delta_exposure=float(
                        (arm.mean_gross - base.mean_gross).median()
                    ),
                    median_delta_turnover=float(
                        (arm.annual_turnover - base.annual_turnover).median()
                    ),
                )
            )
    pd.DataFrame(paired).to_csv(P / "paired_folds.csv", index=False)
    mechanisms(all_results)
    write_json(
        P / "audit.json",
        dict(
            new_accounts=60,
            reused_references=12,
            total_accounts=72,
            holdout_accessed=False,
            shorting=False,
            corporate_action_proxy=True,
            orders=int(frame.orders.sum()),
            fills=int(frame.fills.sum()),
            plan_sha256=digest(P / "registered_plan.json"),
            source_sha256=digest(Path(__file__)),
            files={
                n: digest(P / n)
                for n in [
                    "all_results.csv",
                    "continuous_results.csv",
                    "static_results.csv",
                    "paired_folds.csv",
                    "annual_results.csv",
                    "cost_bridge.csv",
                ]
            },
        ),
    )
    print("All 60 new accounts and 12 fixed references reconciled", flush=True)


if __name__ == "__main__":
    import sys

    run("--completed-only" in sys.argv)
