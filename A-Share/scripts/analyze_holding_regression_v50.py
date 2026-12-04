"""Common-target forecast IC and independent cash/share/NAV audit of v50."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from analyze_framework_review_v35 import metrics
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_holding_regression_v50"
DATA = ROOT / "data/processed/a_share_audited_research_v49"


def forecast_ic():
    if (P / "forecast_ic.csv").exists():
        return
    keys = pd.read_parquet(
        DATA / "models/inputs/keys.parquet",
        columns=["security_id", "trade_date", "vwap5d"],
    )
    meta = json.loads((DATA / "models/inputs/manifest.json").read_text())
    years = keys.trade_date.dt.year.to_numpy()
    for model in ["ridge", "xgb"]:
        values = np.full(len(keys), np.nan)
        for year in range(2020, 2025):
            ix = np.flatnonzero(years == year)
            score = np.load(
                DATA / f"models/fold_{year}/{model}_scores.npy", mmap_mode="r"
            )
            values[ix] = score[ix - meta["folds"][str(year)]["first"]]
        keys["new_" + model] = values
    keys = keys.loc[keys.trade_date.ge("2020-01-01")]
    root = ROOT / "data/processed/a_share_advanced_pipeline_v37/continuous/scores"
    sm = json.loads((root / "manifest.json").read_text())
    old = pd.read_parquet(
        root / sm["scores"]["path"],
        columns=["security_id", "trade_date", "ridge_score", "xgb_score"],
        filters=[("trade_date", "<", pd.Timestamp("2025-01-01"))],
    )
    old.trade_date = pd.to_datetime(old.trade_date).astype("datetime64[ns]")
    old = old.rename(columns={"ridge_score": "old_ridge", "xgb_score": "old_xgb"})
    frame = keys.merge(old, on=["security_id", "trade_date"], validate="one_to_one")
    names = ["old_ridge", "new_ridge", "old_xgb", "new_xgb", "vwap5d"]
    frame = frame.loc[np.isfinite(frame[names]).all(axis=1)]
    ranks = frame.groupby("trade_date")[names].rank(method="average")
    ranks["trade_date"] = frame.trade_date
    daily = (
        ranks.groupby("trade_date")[names]
        .corr()["vwap5d"]
        .unstack()
        .drop(columns="vwap5d")
    )
    daily.to_csv(P / "daily_forecast_ic.csv")
    daily.mean().rename("mean_rank_ic").to_csv(P / "forecast_ic.csv")
    print("Common-label IC", daily.mean().to_dict(), flush=True)


def audit(path):
    receipt = json.loads((path / "receipt.json").read_text())
    assert not receipt["holdout_accessed"]
    for name, sha in receipt["files"].items():
        assert digest(path / name) == sha
    nav = pd.read_parquet(path / "nav.parquet")
    fills = pd.read_parquet(path / "fills.parquet")
    actions = pd.read_parquet(path / "actions.parquet")
    positions = pd.read_parquet(path / "positions.parquet")
    assert nav.trade_date.max() < pd.Timestamp("2025-01-01").date()
    assert nav.cash.ge(-0.001).all() and fills.cash_after.ge(-0.001).all()
    assert (fills.signal_date < fills.trade_date).all()
    assert (fills.shares > 0).all() and (fills.fill_price > 0).all()
    prior_nav = nav.nav.shift().fillna(1e8)
    np.testing.assert_allclose(
        nav["return"], nav.nav / prior_nav - 1, atol=1e-12, rtol=0
    )
    equity = (
        positions.groupby("trade_date")
        .value.sum()
        .reindex(nav.trade_date, fill_value=0)
    )
    np.testing.assert_allclose(
        nav.nav, nav.cash.to_numpy() + equity.to_numpy(), atol=1e-5, rtol=0
    )
    used = fills.groupby(["trade_date", "security_id"]).agg(
        quantity=("shares", "sum"), volume=("window_volume", "first")
    )
    assert (used.quantity <= np.floor(0.05 * used.volume)).all()
    cash_delta = (
        fills.notional.where(fills.side.eq("sell"), -fills.notional) - fills.fee
    )
    delta = (
        cash_delta.groupby(fills.trade_date).sum().reindex(nav.trade_date, fill_value=0)
    )
    if len(actions):
        approved = pd.read_csv(DATA / "action_audit.csv")
        approved = approved.loc[
            approved.adjustment_accepted & approved.qfq_status.eq("linked")
        ]
        allowed = set(
            zip(pd.to_datetime(approved.trade_date).dt.date, approved.security_id)
        )
        assert all(
            (r.trade_date, r.security_id) in allowed for r in actions.itertuples()
        )
        np.testing.assert_allclose(
            actions.old_shares * actions.old_price,
            actions.new_shares * actions.reference_price + actions.cash_delta,
            atol=0.011,
            rtol=0,
        )
        delta += (
            actions.groupby("trade_date")
            .cash_delta.sum()
            .reindex(nav.trade_date, fill_value=0)
        )
    np.testing.assert_allclose(
        nav.cash,
        nav.cash.shift().fillna(1e8).to_numpy() + delta.to_numpy(),
        atol=1e-5,
        rtol=0,
    )
    held = (
        positions.pivot(index="trade_date", columns="security_id", values="shares")
        .reindex(nav.trade_date)
        .fillna(0)
    )
    share_flow = (
        fills.assign(delta=np.where(fills.side.eq("buy"), fills.shares, -fills.shares))
        .groupby(["trade_date", "security_id"])
        .delta.sum()
        .unstack(fill_value=0)
    )
    if len(actions):
        action_flow = (
            actions.assign(delta=actions.new_shares - actions.old_shares)
            .groupby(["trade_date", "security_id"])
            .delta.sum()
            .unstack(fill_value=0)
        )
        share_flow = share_flow.add(action_flow, fill_value=0)
    np.testing.assert_allclose(
        held - held.shift().fillna(0),
        share_flow.reindex(index=held.index, columns=held.columns, fill_value=0).fillna(
            0
        ),
        atol=0,
        rtol=0,
    )
    fees = fills.groupby("trade_date").fee.sum().reindex(nav.trade_date, fill_value=0)
    notional = (
        fills.groupby("trade_date").notional.sum().reindex(nav.trade_date, fill_value=0)
    )
    result = {
        **receipt["result"],
        **metrics(
            nav["return"].to_numpy(),
            (nav.trade_date.iloc[-1] - nav.trade_date.iloc[0]).days,
        ),
        "annual_fee_drag": float(np.mean(fees.to_numpy() / prior_nav) * 252),
        "annual_turnover": float(np.mean(notional.to_numpy() / prior_nav) * 252),
        "fee_bps_notional": float(fills.fee.sum() / fills.notional.sum() * 1e4),
        "audit_passed": True,
    }
    print("Audited", path.name, flush=True)
    return result


def run():
    forecast_ic()
    paths = sorted((P / "accounts").glob("*/receipt.json"))
    if len(paths) != 6:
        print("Forecast check ready; paired accounts still running", flush=True)
        return
    results = [audit(p.parent) for p in paths]
    pd.DataFrame(results).to_csv(P / "audited_results.csv", index=False)
    write_json(
        P / "acceptance.json",
        dict(
            accounts=6,
            all_accounts_passed=True,
            holdout_accessed=False,
            source_release_sha256=digest(DATA / "release.json"),
            files={
                str(p.relative_to(P)): digest(p)
                for p in [
                    P / "plan.json",
                    P / "inputs.json",
                    P / "audited_results.csv",
                    P / "forecast_ic.csv",
                    *paths,
                ]
            },
            source_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()
