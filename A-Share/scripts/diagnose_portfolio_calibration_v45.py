"""Measure information compression in frozen return curves; no new fitting."""

from pathlib import Path
import pandas as pd
import numpy as np
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from research_portfolio_decisions_v45 import ROOT, P


def run():
    source = (
        ROOT
        / "data/processed/a_share_advanced_pipeline_v37/continuous/scores/scores.parquet"
    )
    f = pd.read_parquet(
        source,
        columns=[
            "trade_date",
            "security_id",
            "xgb_score",
            "ridge_score",
            "xgb_curve_raw_score",
            "ridge_curve_raw_score",
        ],
    )
    f.trade_date = pd.to_datetime(f.trade_date)
    if f.trade_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Reserved score access")
    records = []
    for day, g in f.groupby("trade_date", sort=False):
        for model in ["xgb", "ridge"]:
            top = g.sort_values(
                [f"{model}_score", "security_id"],
                ascending=[False, True],
                kind="stable",
            ).head(400)
            mu = top[f"{model}_curve_raw_score"].to_numpy()
            m = mu[:200]
            records.append(
                dict(
                    trade_date=day,
                    model=model,
                    top200_max_tie_fraction=float(np.mean(m == m.max())),
                    top400_curve_spread_bps=float((mu.max() - mu.min()) * 1e4),
                    top400_curve_iqr_bps=float(
                        (np.quantile(mu, 0.75) - np.quantile(mu, 0.25)) * 1e4
                    ),
                    top200_curve_unique=int(len(np.unique(m))),
                    top400_score_spread=float(
                        top[f"{model}_score"].max() - top[f"{model}_score"].min()
                    ),
                )
            )
    daily = pd.DataFrame(records)
    daily.to_csv(P / "calibration_resolution_daily.csv", index=False)
    summary = daily.groupby("model").agg(
        median_top200_max_tie_fraction=("top200_max_tie_fraction", "median"),
        median_top400_curve_spread_bps=("top400_curve_spread_bps", "median"),
        median_top400_curve_iqr_bps=("top400_curve_iqr_bps", "median"),
        median_top200_curve_unique=("top200_curve_unique", "median"),
    )
    summary.to_csv(P / "calibration_resolution.csv")
    write_json(
        P / "calibration_resolution.json",
        dict(
            holdout_accessed=False,
            new_model_fitting=False,
            descriptive_mechanism_not_causal_proof=True,
            input_sha256=digest(source),
            source_sha256=digest(Path(__file__)),
            files={
                n: digest(P / n)
                for n in [
                    "calibration_resolution_daily.csv",
                    "calibration_resolution.csv",
                ]
            },
        ),
    )
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    run()
