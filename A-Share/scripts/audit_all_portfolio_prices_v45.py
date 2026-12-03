"""Check every new/static/continuous fill basis against independent daily prices."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from quant_research.research_review import digest, checked_file
from fit_rich_factor_study import write_json
from research_portfolio_decisions_v45 import ROOT, P, CFG


def run():
    daily_paths = [
        ROOT
        / f"data/processed/a_share_repaired_research_v24/daily/year={y}/data.parquet"
        for y in range(2020, 2025)
    ]
    daily = pd.concat(
        [
            pd.read_parquet(
                path,
                columns=[
                    "trade_date",
                    "security_id",
                    "low",
                    "high",
                    "close",
                    "observed_trade",
                ],
            )
            for path in daily_paths
        ],
        ignore_index=True,
    )
    daily.trade_date = pd.to_datetime(daily.trade_date)
    if daily.duplicated(["trade_date", "security_id"]).any():
        raise ValueError("Duplicate canonical securities")
    cohorts = [
        ("primary", P, list(CFG["variants"])),
        ("reference", ROOT / CFG["reference"], ["strict_long"]),
        (
            "frequency",
            ROOT / "data/processed/a_share_portfolio_frequency_control_v45",
            ["daily_equal"],
        ),
        (
            "rank_ties",
            ROOT / "data/processed/a_share_portfolio_rank_tie_control_v45",
            ["economic_rank_ties"],
        ),
    ]
    blocks = []
    sources = {}
    for cohort, root, variants in cohorts:
        for fold in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]:
            for model in CFG["models"]:
                for variant in variants:
                    folder = root / fold / f"{model}__{variant}"
                    receipt = json.loads((folder / "receipt.json").read_text())
                    file = folder / "fills.parquet"
                    checked_file(file, receipt["files"]["fills.parquet"])
                    f = pd.read_parquet(
                        file,
                        columns=[
                            "trade_date",
                            "security_id",
                            "base_price",
                            "notional",
                            "price_basis",
                        ],
                    )
                    f.trade_date = pd.to_datetime(f.trade_date)
                    for key, val in dict(
                        cohort=cohort, fold=fold, model=model, variant=variant
                    ).items():
                        f[key] = val
                    blocks.append(f)
                    sources[str(file.relative_to(ROOT))] = receipt["files"][
                        "fills.parquet"
                    ]
    fills = pd.concat(blocks, ignore_index=True)
    frame = fills.merge(
        daily, on=["trade_date", "security_id"], how="left", validate="many_to_one"
    )
    if frame.close.isna().any() or frame.trade_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Missing or reserved prices")
    frame["outside"] = frame.base_price.lt(frame.low - 0.010001) | frame.base_price.gt(
        frame.high + 0.010001
    )
    frame["nontrading"] = ~frame.observed_trade.astype(bool)
    frame["fallback"] = frame.price_basis.eq("known_reference")
    result = (
        frame.groupby(["cohort", "fold", "model", "variant"], sort=False)
        .agg(
            fills=("base_price", "size"),
            outside_count=("outside", "sum"),
            nontrading_count=("nontrading", "sum"),
            reference_fallbacks=("fallback", "sum"),
        )
        .reset_index()
    )
    result.to_csv(P / "all_case_price_quality.csv", index=False)
    failures = frame.loc[frame.outside | frame.nontrading | frame.fallback]
    failures.head(100).to_csv(P / "all_case_price_failures.csv", index=False)
    if len(result) != 96 or len(failures):
        raise ValueError(
            f"Incomplete or inconsistent all-case prices: accounts={len(result)},bad fills={len(failures)}"
        )
    write_json(
        P / "all_case_price_audit.json",
        dict(
            accounts=96,
            new_accounts=84,
            reused_references=12,
            fills=len(frame),
            outside_daily_range_count=0,
            nontrading_fills=0,
            reference_fallbacks=0,
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
            daily_sha256={str(p.relative_to(ROOT)): digest(p) for p in daily_paths},
            fill_sha256=sources,
            files={
                n: digest(P / n)
                for n in ["all_case_price_quality.csv", "all_case_price_failures.csv"]
            },
        ),
    )
    print(
        "All 96 static/continuous account fill bases verified:",
        len(frame),
        "fills",
        flush=True,
    )


if __name__ == "__main__":
    run()
