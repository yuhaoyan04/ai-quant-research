"""Replay real disclosed distributions against unadjusted daily marks."""

from datetime import date
from decimal import Decimal
import json

import pandas as pd

from collect_entitlement_calendar_v56 import P, PARENT, save
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import load_settings
from quant_research.physical_entitlements import Distribution
from quant_research.research_review import digest
from physical_account_v56 import PhysicalAccount


def case(code, year, ex_date):
    name = f"{code}__{year}.json"
    path = P / "baostock" / name
    if not path.exists():
        path = PARENT / "dividends" / name
    raw = json.loads(path.read_text())
    matches = [
        dict(zip(raw["fields"], v))
        for v in raw["rows"]
        if v[raw["fields"].index("dividOperateDate")] == ex_date
    ]
    assert len(matches) == 1
    row = matches[0]
    d = lambda field: date.fromisoformat(row[field]) if row.get(field) else None
    cash = Decimal(row["dividCashPsBeforeTax"] or "0")
    stock = Decimal(row["dividStocksPs"] or "0") + Decimal(
        row["dividReserveToStockPs"] or "0"
    )
    event = Distribution(
        event_id=f"{code}:{ex_date}",
        security_id=code,
        record_date=d("dividRegistDate"),
        ex_date=d("dividOperateDate"),
        pay_date=d("dividPayDate"),
        stock_listing_date=d("dividStockMarketDate"),
        cash_per_share=cash,
        stock_per_share=stock,
        evidence=f"{path.relative_to(ROOT)}:sha256:{digest(path)}",
    )
    end = max(t for t in (event.pay_date, event.stock_listing_date, event.ex_date) if t)
    f = pd.read_parquet(
        ROOT / "data/processed/a_share_audited_research_v54/history.parquet",
        filters=[
            ("instrument_id", "=", code),
            ("trade_date", ">=", pd.Timestamp(event.record_date)),
            ("trade_date", "<=", pd.Timestamp(end)),
        ],
        columns=["trade_date", "close", "pre_close", "observed_trade"],
    ).sort_values("trade_date")
    f = f.loc[f.observed_trade]
    assert pd.Timestamp(f.trade_date.iloc[0]).date() == event.record_date
    quantity = 1000
    capital = quantity * float(f.close.iloc[0])
    account = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[event],
        capital=capital,
        execution_mode="ideal",
    )
    results = []
    for r in f.itertuples():
        day = pd.Timestamp(r.trade_date).date()
        account.begin(day)
        if day == event.record_date:
            account.positions[code] = quantity
            account.prices[code] = float(r.close)
            account.cash = 0
        record = account.close({code: float(r.close)})
        # Independent economic wealth: entitlements are based on the original
        # 1000 shares, not current shares and not a reference-price ratio.
        shares = quantity + (int(quantity * stock) if day >= event.ex_date else 0)
        expected = shares * float(r.close) + (
            float(quantity * cash) if day >= event.ex_date else 0
        )
        assert abs(record["nav"] - expected) < 1e-6
        expected_tradeable = quantity + (
            int(quantity * stock)
            if event.stock_listing_date and day >= event.stock_listing_date
            else 0
        )
        assert account.positions[code] == expected_tradeable
        if event.pay_date and day < event.pay_date:
            assert account.cash == 0
        results.append(
            dict(
                trade_date=str(day),
                raw_close=float(r.close),
                tradeable_shares=account.positions[code],
                locked_stock_value=record["stock_receivable_value"],
                cash_receivable=record["distribution_receivable"],
                cash=record["cash"],
                nav=record["nav"],
                independent_expected_nav=expected,
            )
        )
    return dict(
        code=code,
        record_date=str(event.record_date),
        ex_date=str(event.ex_date),
        pay_date=str(event.pay_date),
        stock_listing_date=str(event.stock_listing_date),
        actual_cash_per_share=str(cash),
        actual_stock_per_share=str(stock),
        evidence=event.evidence,
        initial_capital=capital,
        path=results,
    )


def main():
    examples = [case("sh.600000", 2010, "2010-06-10")]
    # Do not log in while the single-session bulk collector is running. This
    # second case is added only when its metadata is already locally cached.
    path = P / "baostock/sh.600519__2024.json"
    if path.exists():
        examples.append(case("sh.600519", 2024, "2024-06-19"))
    save(
        P / "real_distribution_examples.json",
        dict(
            status="PASSED_REAL_RAW_PRICE_EXAMPLES",
            examples=examples,
            source_sha256=digest(__file__),
            holdout_outcomes_accessed=False,
            fees_or_active_orders_tested=False,
            note="Real-price buy-and-hold accounting examples; execution/fees are tested separately.",
        ),
    )
    print("Real physical examples passed", len(examples), flush=True)


if __name__ == "__main__":
    main()
