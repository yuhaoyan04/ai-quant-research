"""Verify the rebuilt accounts and pin an immutable, research-only data release."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from build_audited_data_v48 import P, CONFIG
from fit_rich_factor_study import write_json


def check_account(path, market):
    receipt = json.loads((path / "receipt.json").read_text())
    assert not receipt["holdout_accessed"]
    for name, expected in receipt["files"].items():
        assert digest(path / name) == expected, path / name
    nav = pd.read_parquet(path / "nav.parquet")
    positions = pd.read_parquet(path / "positions.parquet")
    sleeves = pd.read_parquet(path / "sleeves.parquet")
    orders = pd.read_parquet(path / "orders.parquet")
    fills = pd.read_parquet(path / "fills.parquet")
    actions = pd.read_parquet(path / "actions.parquet")
    assert nav.trade_date.max() < pd.Timestamp("2025-01-01")
    assert nav.cash.ge(-1e-7).all() and sleeves.cash.ge(-1e-7).all()
    pnl = nav[
        [
            "overnight_pnl",
            "before_execution_pnl",
            "execution_pnl",
            "after_execution_pnl",
        ]
    ].sum(axis=1)
    np.testing.assert_allclose(pnl, nav.nav - nav.previous_nav, atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        nav.previous_nav.iloc[1:], nav.nav.iloc[:-1], atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(nav.return_, pnl / nav.previous_nav, atol=1e-12, rtol=0)
    by_day = (
        positions.groupby("trade_date").pnl.sum().reindex(nav.trade_date, fill_value=0)
    )
    np.testing.assert_allclose(by_day, pnl, atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        sleeves.groupby("trade_date").nav.sum().reindex(nav.trade_date),
        nav.nav,
        atol=1e-5,
        rtol=0,
    )
    stock_value = (
        positions.groupby("trade_date")
        .value.sum()
        .reindex(nav.trade_date, fill_value=0)
    )
    np.testing.assert_allclose(
        stock_value + nav.cash.to_numpy() + nav.receivables.to_numpy(),
        nav.nav,
        atol=1e-5,
        rtol=0,
    )
    assert (orders.entry_session == orders.signal_session + 1).all()
    assert (orders.expiry_session == orders.signal_session + 6).all()
    assert (orders.remaining == orders.requested - orders.filled).all()
    assert (
        fills.filled.gt(0).all()
        and fills.price.gt(0).all()
        and fills.cash_after.ge(0).all()
    )
    assert (pd.to_datetime(fills.fill_at) >= pd.to_datetime(fills.submitted_at)).all()
    # Quantity is shared across buy/sell and every sleeve, not multiplied by five.
    used = (
        fills.assign(trade_date=pd.to_datetime(fills.trade_date))
        .groupby(["security_id", "trade_date"])
        .filled.sum()
    )
    aligned = used.reset_index().merge(
        market, on=["security_id", "trade_date"], validate="one_to_one"
    )
    assert len(aligned) == len(used)
    assert (aligned.filled <= np.floor(aligned.shares * 0.05 + 1e-8)).all()
    session = pd.Index(pd.to_datetime(nav.trade_date))
    fill_index = session.get_indexer(pd.to_datetime(fills.trade_date))
    sell = fills.side.eq("sell").to_numpy()
    assert (fill_index[sell] > fills.entry_session.to_numpy()[sell]).all()
    # Independent statutory stamp-rate schedule for this 2020–2024 replay.
    rate = np.where(
        pd.to_datetime(fills.trade_date) < pd.Timestamp("2023-08-28"), 0.001, 0.0005
    )
    expected_stamp = np.where(fills.side.eq("sell"), fills.notional * rate, 0)
    # Child-level cent rounding differs from parent multiplication by <=.005/child.
    assert (
        np.abs(fills.stamp - expected_stamp) <= 0.00501 * fills.fee_children + 0.011
    ).all()
    if len(actions):
        approved = pd.read_csv(P / "action_audit.csv")
        approved = approved.loc[
            approved.adjustment_accepted & approved.qfq_status.eq("linked")
        ]
        approved["action_id"] = (
            approved.trade_date.astype(str) + ":" + approved.security_id
        )
        assert actions.action_id.isin(approved.action_id).all()
        assert actions.evidence.isin(["dividend_terms", "primary_document"]).all()
        np.testing.assert_allclose(
            actions.old_shares * actions.old_price,
            actions.new_shares * actions.reference_price + actions.residual_cash,
            atol=0.011,
            rtol=0,
        )
    daily_turnover = (
        fills.assign(trade_date=pd.to_datetime(fills.trade_date))
        .groupby("trade_date")
        .notional.sum()
        .reindex(nav.trade_date, fill_value=0)
        .to_numpy()
        / nav.previous_nav.to_numpy()
    )
    return dict(
        model=receipt["result"]["model"],
        fold=receipt["result"]["fold"],
        sessions=len(nav),
        fills=len(fills),
        partial_orders=int(orders.reason.eq("partial").sum()),
        blocked_orders=int(orders.filled.eq(0).sum()),
        max_overdue=int(nav.overdue_positions.max()),
        corporate_position_events=len(actions),
        annual_turnover=float(np.mean(daily_turnover) * 252),
        max_pnl_bridge_error=float(np.max(np.abs(pnl - (nav.nav - nav.previous_nav)))),
        passed=True,
    )


def run():
    if (P / "release.json").exists():
        frozen = json.loads((P / "release.json").read_text())
        for name, sha in frozen["files"].items():
            assert digest(ROOT / name) == sha, name
        print("Existing immutable release verified", flush=True)
        return
    acceptance = json.loads((P / "acceptance.json").read_text())
    assert acceptance["research_dataset_passed"] and not acceptance["holdout_accessed"]
    market = pd.read_parquet(
        P / "market.parquet", columns=["security_id", "trade_date", "shares"]
    )
    paths = sorted((P / "backtests").glob("*/*/receipt.json"))
    assert len(paths) == 12, "All two-model/five-split and continuous accounts required"
    checks = []
    for path in paths:
        checks.append(check_account(path.parent, market))
        print("Account verified", path.parent.relative_to(P), flush=True)
    pd.DataFrame(checks).to_csv(P / "backtest_acceptance.csv", index=False)
    # Pin each endpoint upstream, including the old scale that was undone before
    # applying the new daily scale. Shared raw bars stay content-addressed.
    ancestors = [
        ROOT / "data/processed/a_share_execution_window_labels_v8/manifest.json",
        ROOT
        / "data/processed/a_share_research_20060104_20261125_v1/five_minute/manifest.json",
        ROOT
        / "data/processed/a_share_research_20060104_20261125_v1/five_minute/security_days.parquet",
        ROOT
        / "data/processed/a_share_repaired_research_v24/five_minute/replacements.parquet",
        ROOT / "data/a_share_full/adjustment_events.parquet",
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        ROOT / "data/a_share_full/calendar.parquet",
        ROOT / "data/a_share_full/instrument_coverage.parquet",
        ROOT / "config/final_factor_columns_v32.yaml",
        ROOT / "config/action_exceptions_v48.yaml",
        ROOT / "config/intraday_backtest.yaml",
        CONFIG,
    ]
    ancestors += [
        ROOT
        / f"data/processed/minute_qfq_code_changes_v1/daily/year={year}/data.parquet"
        for year in range(2010, 2025)
    ]
    files = [
        x
        for x in P.rglob("*")
        if x.is_file() and x.name != "release.json" and "backtests" not in x.parts
    ]
    files += [p for p in (ROOT / "scripts").glob("*audited*v48.py")]
    files += [
        ROOT / "src/quant_research/corporate_action_evidence.py",
        ROOT / "src/quant_research/scheduled_long_replay_v48.py",
        ROOT / "src/quant_research/audited_minute_view.py",
    ]
    files += paths + [P / "backtests/results.csv"]
    all_files = sorted(set(files + ancestors))
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = dict(
            zip(
                [str(x.relative_to(ROOT)) for x in all_files],
                pool.map(digest, all_files),
            )
        )
    write_json(
        P / "release.json",
        dict(
            status="FROZEN_FOR_RESEARCH",
            production_approved=False,
            dataset=str(P.relative_to(ROOT)),
            holdout_outcomes_accessed=False,
            historical_holdout_pristine=False,
            acceptance=acceptance,
            accounts_passed=len(checks),
            files=hashes,
            minute_storage="Immutable content-addressed raw parent plus v49 history scale map and six restored source days; stale QFQ columns overridden by AuditedMinuteView",
            unconfirmed_policy="Keep raw rows, split adjustment segments, do not fill Y",
            corporate_action_basis=acceptance["price_basis"],
            source_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()
