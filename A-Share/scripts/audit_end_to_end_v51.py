"""Independent saved-ledger and fit-boundary acceptance for the paired study."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from quant_research.research_review import digest
from quant_research.intraday_backtest import load_settings
from fit_rich_factor_study import write_json
from research_end_to_end_v51 import P, DATA, context, tasks, task_id


@lru_cache(maxsize=1)
def approved_action_keys():
    proof = pd.read_parquet(
        P / "data_audit/dated_action_proofs.parquet",
        columns=["instrument_id", "trade_date"],
    )
    special = pd.read_csv(
        P / "data_audit/primary_document_exceptions.csv",
        usecols=["instrument_id", "trade_date"],
    )
    links = pd.concat([proof, special], ignore_index=True)
    links.trade_date = pd.to_datetime(links.trade_date)
    stable = pd.read_csv(
        DATA / "action_audit.csv",
        usecols=[
            "security_id",
            "instrument_id",
            "trade_date",
            "adjustment_accepted",
            "qfq_status",
        ],
    )
    stable = stable.loc[stable.adjustment_accepted & stable.qfq_status.eq("linked")]
    stable.trade_date = pd.to_datetime(stable.trade_date)
    verified = stable.merge(
        links, on=["instrument_id", "trade_date"], validate="one_to_one"
    )
    expected = json.loads((P / "data_audit/certificate.json").read_text())[
        "nonidentity_links"
    ]
    assert len(verified) == expected
    return set(zip(verified.trade_date.dt.date, verified.security_id))


@lru_cache(maxsize=1)
def unresolved_inventory_links():
    market = pd.read_parquet(
        DATA / "market.parquet", columns=["security_id", "trade_date", "qfq_status"]
    )
    market.trade_date = pd.to_datetime(market.trade_date).dt.date
    bad = market.loc[market.qfq_status.eq("unconfirmed_action_break")]
    days = sorted(market.trade_date.unique())
    return set(zip(bad.trade_date, bad.security_id)), dict(zip(days[:-1], days[1:]))


def audit_account(path):
    path = Path(path)
    receipt = json.loads((path / "receipt.json").read_text())
    assert not receipt["holdout_accessed"]
    for f, sha in receipt["files"].items():
        assert digest(path / f) == sha, (path, f)
    nav = pd.read_parquet(path / "nav.parquet")
    positions = pd.read_parquet(path / "positions.parquet")
    fills = pd.read_parquet(path / "fills.parquet")
    actions = pd.read_parquet(path / "actions.parquet")
    ss = pd.read_parquet(path / "sleeves.parquet")
    spec = receipt["spec"]
    unresolved, next_day = unresolved_inventory_links()
    crossed = [
        (next_day.get(r.trade_date), r.security_id)
        for r in positions.itertuples()
        if r.shares and (next_day.get(r.trade_date), r.security_id) in unresolved
    ]
    assert not crossed, (
        "Inventory crossed an uncorroborated reference link",
        path.name,
        crossed[:10],
    )
    assert nav.trade_date.max() < pd.Timestamp("2025-01-01").date()
    prior = nav.nav.shift().fillna(1e8)
    np.testing.assert_allclose(nav["return"], nav.nav / prior - 1, atol=1e-12, rtol=0)
    assert (
        abs(nav.nav.iloc[0] - 1e8) < 1e-6
    ), "An uninitialized account must start in cash"
    equity = (
        positions.groupby("trade_date")
        .value.sum()
        .reindex(nav.trade_date, fill_value=0)
    )
    np.testing.assert_allclose(
        nav.nav, nav.cash.to_numpy() + equity.to_numpy(), atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(
        positions[[f"sleeve_{i}_shares" for i in range(5)]].sum(axis=1),
        positions.shares,
        atol=0,
        rtol=0,
    )
    np.testing.assert_allclose(
        ss.groupby("trade_date").nav.sum().reindex(nav.trade_date),
        nav.nav,
        atol=1e-4,
        rtol=0,
    )
    np.testing.assert_allclose(
        ss.groupby("trade_date").return_contribution.sum().reindex(nav.trade_date),
        nav["return"],
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        nav.nav - prior,
        nav.overnight_pnl + nav.intraday_pnl - nav.fees - nav.borrow_fee,
        atol=0.1,
        rtol=0,
    )
    assert not fills.empty and (fills.signal_date < fills.trade_date).all()
    assert (
        pd.to_datetime(fills.reference_at) <= pd.to_datetime(fills.submitted_at)
    ).all()
    assert (pd.to_datetime(fills.submitted_at) <= pd.to_datetime(fills.fill_at)).all()
    if receipt["spec"]["label"] == "open5d":
        reserved = pd.read_parquet(path / "opening_reservations.parquet")
        assert not reserved.empty and not reserved.same_auction_sale_proceeds_used.any()
        day = reserved.groupby("trade_date").agg(
            total=("reserved_total_cash", "sum"),
            free=("reserved_free_cash", "sum"),
            initial_cash=("initial_cash", "first"),
            initial_free=("initial_free_cash", "first"),
        )
        assert (
            day.total.le(day.initial_cash + 0.001).all()
            and day.free.le(day.initial_free + 0.001).all()
        )
        starting_cash = nav.cash.shift().fillna(1e8) - nav.borrow_fee
        if not actions.empty:
            starting_cash += (
                actions.groupby("trade_date")
                .cash_delta.sum()
                .reindex(nav.trade_date, fill_value=0)
                .to_numpy()
            )
        cash_by_day = pd.Series(starting_cash.to_numpy(), index=nav.trade_date)
        np.testing.assert_allclose(
            day.initial_cash, cash_by_day.reindex(day.index), atol=0.02, rtol=0
        )
        match = fills.loc[~fills.kind.eq("long_sell")].merge(
            reserved[["trade_date", "security_id", "kind", "allowed"]],
            on=["trade_date", "security_id", "kind"],
            validate="one_to_one",
        )
        assert (
            len(match) == (~fills.kind.eq("long_sell")).sum()
            and match.shares.le(match.allowed).all()
        )
        buy = fills.side.eq("buy")
        assert (
            fills.loc[buy, "fill_price"]
            .le(fills.loc[buy, "submitted_limit"] + 0.000001)
            .all()
        )
        assert (
            fills.loc[~buy, "fill_price"]
            .ge(fills.loc[~buy, "submitted_limit"] - 0.000001)
            .all()
        )
    assert (
        fills.shares.gt(0).all()
        and fills.fill_price.gt(0).all()
        and fills.cash_after.ge(-0.001).all()
    )
    used = fills.groupby(["trade_date", "security_id"]).agg(
        quantity=("shares", "sum"), volume=("window_volume", "first")
    )
    assert used.quantity.le(
        np.floor(spec.get("participation", 0.05) * used.volume)
    ).all()
    # Independently verify fee addition and the dated stamp schedule. Child-fee
    # minima and venue changes have separate boundary unit tests.
    allfee = fills.commission + fills.stamp + fills.transfer + fills.fixed_fee
    np.testing.assert_allclose(allfee, fills.fee, atol=1e-7, rtol=0)
    expected_stamp = np.where(
        fills.side.eq("sell"),
        fills.notional
        * np.where(
            pd.to_datetime(fills.trade_date) < pd.Timestamp("2023-08-28"), 0.001, 0.0005
        ),
        0,
    )
    # Stamp is rounded per fee child. At most one half-cent per child.
    assert (np.abs(expected_stamp - fills.stamp) <= 0.00501 * fills.fee_children).all()
    cashflow = (
        (fills.notional.where(fills.side.eq("sell"), -fills.notional) - fills.fee)
        .groupby(fills.trade_date)
        .sum()
        .reindex(nav.trade_date, fill_value=0)
    )
    if not actions.empty:
        allowed = approved_action_keys()
        assert all(
            (r.trade_date, r.security_id) in allowed for r in actions.itertuples()
        )
        court = pd.read_csv(P / "data_audit/primary_document_exceptions.csv")
        court = court.loc[court.instrument_id.isin(["sz.000981", "sh.601258"])]
        court_keys = set(
            zip(pd.to_datetime(court.trade_date).dt.date, court.security_id)
        )
        assert not any(
            (r.trade_date, r.security_id) in court_keys for r in actions.itertuples()
        ), "Court reference alone cannot establish physical old-holder allocations"
        np.testing.assert_allclose(
            actions.old_shares * actions.old_price,
            actions.new_shares * actions.reference_price + actions.cash_delta,
            atol=0.011,
            rtol=0,
        )
        cashflow += (
            actions.groupby("trade_date")
            .cash_delta.sum()
            .reindex(nav.trade_date, fill_value=0)
        )
    cashflow -= nav.borrow_fee.to_numpy()
    np.testing.assert_allclose(
        nav.cash,
        nav.cash.shift().fillna(1e8).to_numpy() + cashflow.to_numpy(),
        atol=1e-4,
        rtol=0,
    )
    held = (
        positions.pivot(index="trade_date", columns="security_id", values="shares")
        .reindex(nav.trade_date)
        .fillna(0)
    )
    available = held.shift().fillna(0)
    flow = (
        fills.assign(delta=np.where(fills.side.eq("buy"), fills.shares, -fills.shares))
        .groupby(["trade_date", "security_id"])
        .delta.sum()
        .unstack(fill_value=0)
    )
    if not actions.empty:
        extra = (
            actions.assign(delta=actions.new_shares - actions.old_shares)
            .groupby(["trade_date", "security_id"])
            .delta.sum()
            .unstack(fill_value=0)
        )
        flow = flow.add(extra, fill_value=0)
        available = available.add(
            extra.reindex(index=held.index, columns=held.columns, fill_value=0).fillna(
                0
            ),
            fill_value=0,
        )
    closing = (
        fills.loc[fills.kind.isin(["long_sell", "cover"])]
        .groupby(["trade_date", "security_id"])
        .shares.sum()
        .unstack(fill_value=0)
    )
    closing = closing.reindex(
        index=held.index, columns=held.columns, fill_value=0
    ).fillna(0)
    assert (
        closing.le(available.abs()).all().all()
    ), "T+1 closing quantity exceeded start-of-day inventory"
    np.testing.assert_allclose(
        held - held.shift().fillna(0),
        flow.reindex(index=held.index, columns=held.columns, fill_value=0).fillna(0),
        atol=0,
        rtol=0,
    )
    return dict(
        id=path.name,
        accounting_passed=True,
        margin_resolved=not nav.margin_deficit.gt(0.02).any(),
        pnl_max_error=float(nav.pnl_residual.abs().max()),
        receipt_sha256=digest(path / "receipt.json"),
    )


def run(workers=12):
    c = context()
    release = json.loads((P / "data_release.json").read_text())
    assert (
        release["status"] == "FROZEN_FOR_RESEARCH" and not release["holdout_accessed"]
    )
    for name, sha in release["files"].items():
        assert digest(P / name) == sha, name
    integrated = json.loads((P / "training_table_release.json").read_text())
    assert (
        integrated["model_interface_exact"] and integrated["all_source_rows_retained"]
    )
    for name, sha in integrated["files"].items():
        assert digest(P / name) == sha, name
    fitpaths = sorted((P / "fits").glob("*/receipt.json"))
    assert len(fitpaths) == len(tasks()) + 8, (len(fitpaths), len(tasks()) + 8)
    checks = []
    for path in fitpaths:
        r = json.loads(path.read_text())
        label, name, x, y, start, cut, end, group = r["task"]
        assert pd.Timestamp(r["last_known"]) < pd.Timestamp(cut)
        idx = (
            (c["dates"] >= np.datetime64(start))
            & (c["dates"] < np.datetime64(cut))
            & (c["known"] < np.datetime64(cut))
            & np.isfinite(c["y"][label][:, 0])
        )
        assert int(idx.sum()) == r["result"]["train_rows"]
        assert digest(path.parent / "prediction.npy") == r["prediction_sha256"]
        prediction = np.load(path.parent / "prediction.npy", mmap_mode="r")
        assert (
            np.isfinite(prediction).all() and len(prediction) == r["last"] - r["first"]
        )
        assert r["first"] == np.searchsorted(c["dates"], np.datetime64(cut))
        assert r["last"] == np.searchsorted(c["dates"], np.datetime64(end))
        if name == "gbdt":
            assert r["parameters"]["early_stopping"] is False
        positions = np.unique(
            np.linspace(r["first"], r["last"] - 1, min(97, len(prediction))).astype(int)
        )
        model_path = path.parent / "model.joblib"
        if model_path.exists():
            model = joblib.load(model_path)
            if isinstance(model, dict):
                coef = model["coefficients"]
                reproduced = c["x"][x][positions] @ coef[1:] + coef[0]
                if name in {"lasso", "elasticnet"}:
                    stats = np.load(P / "statistics" / f"{x}_{label}.npz")
                    eligible = (
                        (c["day_dates"] >= np.datetime64(start))
                        & (c["day_dates"] < np.datetime64(cut))
                        & (c["day_known"] < np.datetime64(cut))
                        & (stats["counts"] > 0)
                    )
                    g = stats["gram"][eligible].mean(axis=0)
                    cross = stats["cross"][eligible, :, 1].mean(axis=0)
                    gradient = (g @ coef - cross)[1:]
                    alpha, l1 = (0.00002, 1.0) if name == "lasso" else (0.00004, 0.5)
                    gradient += alpha * (1 - l1) * coef[1:]
                    error = np.where(
                        coef[1:] != 0,
                        np.abs(gradient + alpha * l1 * np.sign(coef[1:])),
                        np.maximum(np.abs(gradient) - alpha * l1, 0),
                    )
                    assert error.max() < 1e-8, (path, float(error.max()))
            else:
                reproduced = model.predict(c["x"][x][positions])
        else:
            weights = pd.read_csv(path.parent / "factor_weights.csv")
            assert (
                np.abs(weights.weight.sum()) <= 1.000001
                and abs(np.abs(weights.weight).sum() - 1) < 1e-9
            )
            source = "z" if name.startswith("z_") else "rank"
            reproduced = c["x"][source][positions] @ weights.weight.to_numpy()
        np.testing.assert_allclose(
            reproduced.astype("float32"),
            prediction[positions - r["first"]],
            atol=1e-7,
            rtol=1e-6,
        )
        checks.append(
            dict(
                id=path.parent.name,
                last_known=r["last_known"],
                cut=cut,
                train_rows=int(idx.sum()),
                saved_model_prediction_checked=True,
                passed=True,
            )
        )
    pd.DataFrame(checks).to_csv(P / "fit_acceptance.csv", index=False)
    plans = [
        json.loads((P / n).read_text())
        for n in ["paired_replay_plan.json", "final_replay_plan.json"]
    ]
    specs = [s for p in plans for s in p["specs"]]
    paths = [P / "accounts" / s["id"] for s in specs]
    approved_action_keys()
    unresolved_inventory_links()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        result = list(pool.map(audit_account, paths))
    pd.DataFrame(result).to_csv(P / "account_acceptance.csv", index=False)
    write_json(
        P / "acceptance.json",
        dict(
            status="PASSED_RESEARCH_CONDITIONAL_EXECUTION",
            all_accounting_passed=True,
            models_checked=len(checks),
            accounts_checked=len(result),
            conditional_margin_unresolved=sum(not r["margin_resolved"] for r in result),
            holdout_accessed=False,
            production_approved=False,
            data_release_sha256=digest(P / "data_release.json"),
            source_sha256=digest(__file__),
            files={
                n: digest(P / n)
                for n in [
                    "fit_acceptance.csv",
                    "account_acceptance.csv",
                    "all_module_results.csv",
                    "final_results.csv",
                    "framework_selection.csv",
                ]
            },
        ),
    )
    print("Paired study accepted", len(checks), len(result), flush=True)


if __name__ == "__main__":
    run()
