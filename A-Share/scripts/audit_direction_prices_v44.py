"""Check continuous-account fill bases against canonical daily OHLC; no filtering."""

from pathlib import Path
import pandas as pd
import numpy as np
from research_direction_execution_v44 import ROOT, P, CFG
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def run():
    parts = [
        ROOT
        / f"data/processed/a_share_repaired_research_v24/daily/year={year}/data.parquet"
        for year in range(2020, 2025)
    ]
    daily = pd.concat(
        [
            pd.read_parquet(
                p,
                columns=[
                    "trade_date",
                    "security_id",
                    "low",
                    "high",
                    "close",
                    "observed_trade",
                ],
            )
            for p in parts
        ],
        ignore_index=True,
    )
    daily.trade_date = pd.to_datetime(daily.trade_date)
    if daily.duplicated(["trade_date", "security_id"]).any():
        raise ValueError("Nonunique canonical daily prices")
    daily = daily.rename(
        columns={"low": "daily_low", "high": "daily_high", "close": "daily_close"}
    )
    rows = []
    samples = []
    for model in CFG["models"]:
        for variant in CFG["variants"]:
            folder = P / f"continuous/{model}__{variant}"
            f = pd.read_parquet(folder / "fills.parquet")
            f.trade_date = pd.to_datetime(f.trade_date)
            f = f.merge(
                daily,
                on=["trade_date", "security_id"],
                how="left",
                validate="many_to_one",
            )
            if f.daily_close.isna().any():
                raise ValueError("Missing canonical fill-day close")
            outside = (
                f.base_price.lt(f.daily_low - 0.010001)
                | f.base_price.gt(f.daily_high + 0.010001)
            ) & f.observed_trade
            fallback = f.price_basis.eq("known_reference")
            rows.append(
                dict(
                    model=model,
                    variant=variant,
                    fill_count=len(f),
                    outside_daily_range_count=int(outside.sum()),
                    outside_notional_fraction=float(
                        f.loc[outside, "notional"].sum() / f.notional.sum()
                    ),
                    fallback_notional_fraction=float(
                        f.loc[fallback, "notional"].sum() / f.notional.sum()
                    ),
                    nontrading_day_fill_count=int(
                        (~f.observed_trade.astype(bool)).sum()
                    ),
                    max_base_to_close_gap=float(
                        (f.base_price / f.daily_close - 1).abs().max()
                    ),
                )
            )
            if outside.any():
                g = f.loc[outside].copy()
                g["model"] = model
                g["variant"] = variant
                samples.append(
                    g[
                        [
                            "model",
                            "variant",
                            "trade_date",
                            "security_id",
                            "kind",
                            "base_price",
                            "daily_low",
                            "daily_high",
                            "daily_close",
                            "notional",
                        ]
                    ].nlargest(10, "notional")
                )
    pd.DataFrame(rows).to_csv(P / "price_quality.csv", index=False)
    (
        pd.concat(samples, ignore_index=True).to_csv(
            P / "price_quality_examples.csv", index=False
        )
        if samples
        else pd.DataFrame().to_csv(P / "price_quality_examples.csv", index=False)
    )
    write_json(
        P / "price_quality_receipt.json",
        dict(
            holdout_accessed=False,
            strategy_filtering_changed=False,
            input_sha256={str(p.relative_to(ROOT)): digest(p) for p in parts},
            files={
                name: digest(P / name)
                for name in ["price_quality.csv", "price_quality_examples.csv"]
            },
            source_sha256=digest(Path(__file__)),
        ),
    )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
