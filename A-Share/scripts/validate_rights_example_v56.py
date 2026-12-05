"""Actual Tianqi offer: 0.3 shareholder quota differs from 0.2934456 issuance ratio."""

from datetime import date
import pandas as pd

from build_rights_registry_v56 import load_rights
from collect_entitlement_calendar_v56 import P, save
from physical_account_v56 import PhysicalAccount
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import load_settings
from quant_research.research_review import digest


def main():
    events = load_rights(P / "rights_working.parquet")
    e = next(
        x
        for x in events
        if x.security_id == "sz.002466" and x.record_date == date(2019, 12, 17)
    )
    history = ROOT / "data/processed/a_share_audited_research_v54/history.parquet"
    f = pd.read_parquet(
        history,
        filters=[
            ("instrument_id", "=", e.security_id),
            ("trade_date", ">=", pd.Timestamp(e.record_date)),
            ("trade_date", "<=", pd.Timestamp(e.listing_date)),
        ],
        columns=["trade_date", "close", "observed_trade"],
    )
    raw = {pd.Timestamp(r.trade_date).date(): r for r in f.itertuples()}
    c = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet",
        filters=[
            ("cal_date", ">=", str(e.record_date)),
            ("cal_date", "<=", str(e.listing_date)),
        ],
    )
    days = sorted(
        pd.to_datetime(c.loc[c.is_open.astype(str).eq("1"), "cal_date"]).dt.date
    )
    old_shares, new_shares = 1000, 300
    subscription_cost = 2625.0
    initial_mark = float(raw[e.record_date].close)
    capital = old_shares * initial_mark + subscription_cost
    a = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[],
        rights_issues=[e],
        capital=capital,
        execution_mode="ideal",
    )
    rows = []
    mark = initial_mark
    for day in days:
        a.begin(day)
        if day == e.record_date:
            a.positions[e.security_id] = old_shares
            a.cash = subscription_cost
            a.prices[e.security_id] = mark
        r = raw.get(day)
        if r is not None and r.observed_trade and r.close > 0:
            mark = float(r.close)
        record = a.close({e.security_id: mark})
        expected = (
            old_shares * mark + subscription_cost
            if day < e.ex_date
            else (old_shares + new_shares) * mark
        )
        assert abs(record["nav"] - expected) < 1e-6
        if day >= e.payment_session:
            assert a.cash == 0
        rows.append(
            dict(
                trade_date=str(day),
                raw_mark=mark,
                mark_basis=(
                    "observed_raw_close"
                    if r is not None and r.observed_trade
                    else "last_raw_close_during_suspension"
                ),
                shares=a.positions.get(e.security_id, 0),
                cash=a.cash,
                subscription_deposit=record["rights_subscription_deposit"],
                locked_new_shares=a.rights.stock_claims.get(e.event_id, 0),
                nav=record["nav"],
                independent_expected_nav=expected,
            )
        )
    assert a.positions[e.security_id] == 1300
    assert len([r for r in a.rights.entries if r["phase"] == "rights_payment"]) == 1
    save(
        P / "real_rights_example.json",
        dict(
            status="PASSED_REAL_RAW_PRICE_RIGHTS_EXAMPLE",
            security_id=e.security_id,
            record_date=str(e.record_date),
            payment_session=str(e.payment_session),
            ex_date=str(e.ex_date),
            listing_date=str(e.listing_date),
            original_shares=1000,
            actual_quota_per_share="0.3",
            subscribed_shares=300,
            subscription_price="8.75",
            cash_paid=2625,
            reference_ratio_from_issuer_result="0.2934456",
            quota_primary_evidence="data/processed/a_share_audited_research_v54/evidence/manual/sz.002466_2019-12-26.pdf",
            quota_primary_sha256=digest(
                ROOT
                / "data/processed/a_share_audited_research_v54/evidence/manual/sz.002466_2019-12-26.pdf"
            ),
            evidence=e.evidence,
            path=rows,
            source_sha256=digest(__file__),
            holdout_outcomes_accessed=False,
            strategy_performance_evaluated=False,
        ),
    )
    print(
        "Real rights example passed",
        len(rows),
        "sessions; 300 subscribed, 2625 paid once",
        flush=True,
    )


if __name__ == "__main__":
    main()
