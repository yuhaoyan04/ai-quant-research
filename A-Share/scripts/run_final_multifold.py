"""Matched rolling-split backtests with causally warmed liquidity history."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
import json
import multiprocessing
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.research_boundary import require_sealed_research_policy
from fit_final_multifold import CFG, P
from fit_rich_factor_study import write_json
import run_close1d_research_replay as replay
import stage_close1d_research_replay as stage

MODELS = CFG["methods"]


def design(year):
    rows = [
        dict(
            model=m,
            variant="framework",
            strategy=f"v32_{year}_{m}__framework",
            source=f"fold{year}_{m}",
            settings={},
        )
        for m in MODELS
    ]
    changes = {
        "no_market": {"exposure_mode": None},
        "constant_market": {"exposure_mode": "external_constant"},
        "pure_equal": {"volatility_weight_power": 0, "exposure_mode": None},
        "positive_raw": {
            "volatility_weight_power": 0,
            "exposure_mode": None,
            "weighting": "positive_raw",
            "output_transform": "raw",
        },
        "softmax_raw": {
            "volatility_weight_power": 0,
            "exposure_mode": None,
            "weighting": "softmax_raw",
            "output_transform": "raw",
        },
        "pure_equal_market": {"volatility_weight_power": 0},
        "positive_raw_market": {
            "volatility_weight_power": 0,
            "weighting": "positive_raw",
            "output_transform": "raw",
        },
    }
    for v, settings in changes.items():
        source = (
            "xgb_final" if v in {"no_market", "constant_market"} else "pure_prediction"
        )
        rows.append(
            dict(
                model="xgb_final",
                variant=v,
                strategy=f"v32_{year}_xgb_final__{v}",
                source=f"fold{year}_{source}",
                settings=settings,
            )
        )
    return rows


def stage_fold(year, root, score_root):
    if (root / "manifest.json").exists():
        return
    parent = ROOT / CFG["reuse_market"]
    pm = json.loads((parent / "manifest.json").read_text())
    assert not pm["holdout_accessed"] and pm["last_session"] == "2024-12-31"
    assert sha(parent / "market.parquet") == pm["files"]["market.parquet"]
    sessions = pd.DatetimeIndex([x for x in pm["sessions"] if x >= f"{year}-01-01"])
    stage.START = sessions[0].date()
    stage.END = sessions[-1].date()
    scores, hashes, extra = stage.screened_score_targets(
        score_root, sessions, 6000, normalize=True, complete_decisions=True
    )
    market = pd.read_parquet(
        parent / "market.parquet",
        filters=[("trade_date", ">=", sessions[0]), ("trade_date", "<=", sessions[-1])],
    )
    assert set(scores.security_id) <= set(market.security_id)
    root.mkdir(parents=True, exist_ok=True)
    stage.write_frame(root / "targets.parquet", scores)
    stage.write_frame(root / "market.parquet", market)
    receipt = dict(
        **extra,
        score_hashes=hashes,
        builder_sha256=sha(Path(__file__)),
        normalized_scores=True,
        complete_decisions=True,
        first_session=str(stage.START),
        last_session=str(stage.END),
        sessions=sessions.strftime("%Y-%m-%d").tolist(),
        candidate_depth=6000,
        target_rows=len(scores),
        market_security_days=len(market),
        daily_manifest_sha256=pm["daily_manifest_sha256"],
        minute_index_manifest_sha256=pm["minute_index_manifest_sha256"],
        reused_market_sha256=sha(parent / "market.parquet"),
        files={n: sha(root / n) for n in ["targets.parquet", "market.parquet"]},
        holdout_accessed=False,
    )
    write_json(root / "manifest.json", receipt)


def replay_fold(args):
    year, workers = args
    root = P / f"fold_{year}"
    out = root / "backtest"
    if (out / "runs/manifest.json").exists():
        return
    assert (root / "scores/manifest.json").exists() and (
        root / "controller/manifest.json"
    ).exists()
    stage_fold(year, out / "market", root / "scores")
    reference = yaml.safe_load((ROOT / CFG["reference"]).read_text())
    rows = design(year)
    # Merge the alternative settings last so each contrast changes only its declared components.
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
        r["strategy"]: {"source": r["source"], **common, **r["settings"]} for r in rows
    }
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).drop(columns="settings").to_csv(out / "design.csv", index=False)
    receipt = json.loads((out / "market/manifest.json").read_text())
    settings = yaml.safe_load(replay.CONFIG.read_text())
    settings.update(
        first_mark=date.fromisoformat(receipt["first_session"]), fold=str(year)
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    replay.DAILY = ROOT / CFG["daily"]
    print("Replay fold", year, "cases", len(policies), flush=True)
    replay.run(
        out / "market",
        out / "runs",
        workers,
        ROOT / reference["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=root / "controller",
        replay_config=out / "replay.yaml",
        planning_market=ROOT / CFG["reuse_market"] / "market.parquet",
    )
    print("Replay fold complete", year, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--fold", type=int)
    a = parser.parse_args()
    require_sealed_research_policy(CFG)
    jobs = [(y, a.workers) for y in (CFG["folds"] if a.fold is None else [a.fold])]
    with ProcessPoolExecutor(
        max_workers=a.parallel, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(replay_fold, jobs))
