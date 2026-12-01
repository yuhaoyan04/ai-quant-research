"""Annual refits joined by signal date; one continuous cash/position ledger."""

from datetime import date
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_final_multifold import CFG, P
from fit_rich_factor_study import write_json
from run_final_multifold import stage_fold
import run_close1d_research_replay as replay


def run():
    root = P / "walkforward"
    score = root / "scores"
    control = root / "controller"
    root.mkdir(exist_ok=True)
    if not (score / "manifest.json").exists():
        tables = []
        exposures = []
        segments = []
        for year in CFG["folds"]:
            f = P / f"fold_{year}"
            m = json.loads((f / "scores/manifest.json").read_text())
            path = f / "scores" / m["scores"]["path"]
            assert sha(path) == m["scores"]["sha256"]
            table = pq.read_table(
                path,
                columns=[
                    "security_id",
                    "trade_date",
                    "instrument_id",
                    "available_date",
                    "xgb_final_score",
                    "pure_prediction_score",
                ],
                filters=[
                    ("trade_date", ">=", date(year, 1, 1)),
                    ("trade_date", "<", date(year + 1, 1, 1)),
                ],
            )
            tables.append(table)
            c = json.loads((f / "controller/manifest.json").read_text())
            assert pd.Timestamp(c["last_label_known"]) < pd.Timestamp(
                c["training_cutoff_exclusive"]
            )
            exp = pd.read_parquet(f / "controller" / c["exposure"]["path"])
            exp = exp.loc[pd.to_datetime(exp.trade_date).dt.year.eq(year)]
            exposures.append(exp)
            segments.append(
                dict(
                    signal_start=f"{year}-01-01",
                    signal_end_exclusive=f"{year+1}-01-01",
                    training_cutoff_exclusive=c["training_cutoff_exclusive"],
                    last_label_known=c["last_label_known"],
                    source_manifest_sha256=sha(f / "controller/manifest.json"),
                )
            )
        score.mkdir(exist_ok=True)
        control.mkdir(exist_ok=True)
        pq.write_table(
            pa.concat_tables(tables), score / "scores.parquet", compression="zstd"
        )
        write_json(
            score / "manifest.json",
            dict(
                **{
                    k: m[k]
                    for k in [
                        "minimum_listing_age_days",
                        "listing_notices_sha256",
                        "listing_age_source_sha256",
                    ]
                },
                holdout_accessed=False,
                scores=dict(
                    path="scores.parquet", sha256=sha(score / "scores.parquet")
                ),
                strategies={
                    "fold2020_xgb_final": "xgb_final_score",
                    "fold2020_pure_prediction": "pure_prediction_score",
                },
                training_segments=segments,
            ),
        )
        pd.concat(exposures, ignore_index=True).to_parquet(
            control / "exposures.parquet", index=False
        )
        write_json(
            control / "manifest.json",
            dict(
                holdout_accessed=False,
                research_end_exclusive="2025-01-01",
                training_cutoff_exclusive="2024-01-01",
                last_label_known=segments[-1]["last_label_known"],
                training_segments=segments,
                exposure=dict(
                    path="exposures.parquet", sha256=sha(control / "exposures.parquet")
                ),
            ),
        )
    stage_fold(2020, root / "market", score)
    reference = yaml.safe_load((ROOT / CFG["reference"]).read_text())
    common = {**reference["base"], **reference["buffer_on"]}
    common.update(
        volatility_weight_power=1,
        exposure_mode="external_ridge",
        fee_scope="child",
        expire_window_orders=True,
        execution_cash_mode="window_start",
        average_fill_price=True,
        half_spread_tick_floor=0.5,
    )
    policies = {
        "walk_framework": dict(source="fold2020_xgb_final", **common),
        "walk_no_market": {
            **common,
            "source": "fold2020_xgb_final",
            "exposure_mode": None,
        },
        "walk_positive_raw": {
            **common,
            "source": "fold2020_pure_prediction",
            "exposure_mode": None,
            "volatility_weight_power": 0,
            "weighting": "positive_raw",
            "output_transform": "raw",
        },
    }
    (root / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    replay.DAILY = ROOT / CFG["daily"]
    if not (root / "runs/manifest.json").exists():
        replay.run(
            root / "market",
            root / "runs",
            3,
            ROOT / reference["execution"]["listing_notices"],
            slippage="vwap_with_impact",
            st_exit_discount_bps=50,
            portfolio_config=root / "policies.yaml",
            external_exposure=control,
            planning_market=ROOT / CFG["reuse_market"] / "market.parquet",
        )


if __name__ == "__main__":
    run()
