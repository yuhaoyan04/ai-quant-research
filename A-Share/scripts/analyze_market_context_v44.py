"""Describe observed research-period markets; cash is not a profitable short."""

from pathlib import Path
import pandas as pd
import numpy as np
from research_direction_execution_v44 import ROOT, P
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def run():
    source = ROOT / "data/a_share_full/benchmark_indices.parquet"
    b = pd.read_parquet(
        source,
        columns=["trade_date", "instrument_id", "close"],
        filters=[
            ("trade_date", ">=", "2020-01-01"),
            ("trade_date", "<", "2025-01-01"),
            ("instrument_id", "in", ["sh.000300", "sh.000905", "sh.000852"]),
        ],
    )
    b.trade_date = pd.to_datetime(b.trade_date)
    levels = b.pivot(
        index="trade_date", columns="instrument_id", values="close"
    ).sort_index()
    if levels.isna().any().any():
        raise ValueError("Missing market description index")
    returns = levels.pct_change().fillna(0)
    nav = levels / levels.iloc[0]
    nav["cash_zero_rate"] = 1.0
    nav.to_parquet(P / "market_nav.parquet")
    annual = (1 + returns).groupby(returns.index.year).prod() - 1
    annual.to_csv(P / "market_annual.csv", index_label="year")
    total = nav.iloc[-1].drop("cash_zero_rate") - 1
    total.rename("total_price_return").to_csv(
        P / "market_total.csv", index_label="instrument_id"
    )
    write_json(
        P / "market_context.json",
        dict(
            first_day=str(nav.index[0].date()),
            last_day=str(nav.index[-1].date()),
            price_indices_exclude_dividends=True,
            first_close_normalization=True,
            zero_interest_cash_total_return=0.0,
            zero_interest_cash_sharpe=None,
            cash_sharpe_reason="zero volatility; undefined",
            holdout_accessed=False,
            input_sha256=digest(source),
            source_sha256=digest(Path(__file__)),
            files={
                name: digest(P / name)
                for name in [
                    "market_nav.parquet",
                    "market_annual.csv",
                    "market_total.csv",
                ]
            },
        ),
    )
    print(total.to_string(), flush=True)


if __name__ == "__main__":
    run()
