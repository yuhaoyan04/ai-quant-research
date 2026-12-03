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
from research_direction_execution_v44 import P, ROOT, CFG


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


def available():
    tasks = [
        (label, m, v)
        for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]
        for m in CFG["models"]
        for v in CFG["variants"]
        if (P / label / f"{m}__{v}/receipt.json").exists()
    ]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(cached_audit, tasks))
    print("Audited completed cases:", len(results), flush=True)


def run():
    for name, sha in json.loads((P / "registered_plan.json").read_text())[
        "sources"
    ].items():
        checked_file(ROOT / name, sha)
    tasks = [
        (label, m, v)
        for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]
        for m in CFG["models"]
        for v in CFG["variants"]
    ]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        frame = pd.DataFrame(list(pool.map(cached_audit, tasks)))
    if len(frame) != 108:
        raise ValueError("Incomplete long-short matrix")
    frame.to_csv(P / "all_results.csv", index=False)
    frame.loc[frame.fold.eq("continuous")].to_csv(
        P / "continuous_results.csv", index=False
    )
    frame.loc[~frame.fold.eq("continuous")].to_csv(
        P / "static_results.csv", index=False
    )
    pairs = []
    for model in CFG["models"]:
        group = frame.loc[frame.model.eq(model) & ~frame.fold.eq("continuous")]
        for profile in CFG["profiles"]:
            baseline = group.loc[group.variant.eq(f"{profile}_long")].set_index("fold")
            for direction in ["short", "long_short"]:
                arm = group.loc[group.variant.eq(f"{profile}_{direction}")].set_index(
                    "fold"
                )
                delta = arm.sharpe - baseline.sharpe
                pairs.append(
                    dict(
                        model=model,
                        execution=profile,
                        direction=direction,
                        reference=f"{profile}_long",
                        median_delta_sharpe=float(delta.median()),
                        min_delta=float(delta.min()),
                        max_delta=float(delta.max()),
                        better_folds=int(delta.gt(0).sum()),
                    )
                )
    pd.DataFrame(pairs).to_csv(P / "paired_folds.csv", index=False)
    names = [
        "all_results.csv",
        "continuous_results.csv",
        "static_results.csv",
        "paired_folds.csv",
    ]
    write_json(
        P / "audit.json",
        dict(
            accounts=108,
            holdout_accessed=False,
            actual_borrow_inventory_verified=False,
            orders=int(frame.orders.sum()),
            fills=int(frame.fills.sum()),
            plan_sha256=digest(P / "registered_plan.json"),
            analysis_source_sha256=digest(Path(__file__)),
            files={name: digest(P / name) for name in names},
        ),
    )
    print(
        "All 108 matched direction/execution accounts reconciled; borrowing remains conditional",
        flush=True,
    )


if __name__ == "__main__":
    import sys

    available() if "--completed-only" in sys.argv else run()
