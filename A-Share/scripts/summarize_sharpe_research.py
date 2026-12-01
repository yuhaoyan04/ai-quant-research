"""Collect completed full-period replays and preserve every researched candidate."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json
from run_close5d_framework_matrix import active_uncertainty
from evaluate_close5d_framework import run as compare_benchmarks
import run_close5d_liquidity as liq
from research_sharpe_uncertainty import simultaneous_sharpe_intervals

OUTPUT = ROOT / "data/processed/a_share_sharpe15_research_v13"
PHASES = {
    "a_share_broad_v7": [
        "matrix",
        "overlay",
        "concentration",
        "sparse",
        "ranking",
        "tight",
        "utility",
        "context",
        "context_control",
        "stress",
        "control_stress",
        "participation",
        "small_participation",
    ],
    "a_share_trend_v7": ["matrix"],
    "a_share_execution_window_v8": ["mean", "quantile", "risk", "long", "longrisk"],
    "a_share_morning_v9": ["mean", "risk", "gap", "flow"],
    "a_share_annual_refresh_v12": ["expanding", "recent5"],
    "a_share_risk_weights_v14": ["weights"],
    "a_share_retention_v15": ["mean", "long"],
    "a_share_afternoon_v16": ["afternoon"],
    "a_share_stock_gates_v17_raw": ["gates_bounded"],
    "a_share_intraday_path_v18": ["path"],
    "a_share_intraday_path_rank_v19": ["rank"],
    "a_share_path_blend_v20": ["blend"],
    "a_share_market_exposure_v21": ["timing"],
    "a_share_market_exposure_stress_v21": ["stress"],
    "a_share_market_exposure_aligned_v21": ["aligned"],
    "a_share_market_exposure_intraday_v22": ["path", "rank"],
}


def case_uid(group, phase, case):
    return f"{group}/{phase}/{case}"


def run():
    runs = []
    missing = []
    for name, phases in PHASES.items():
        for phase in phases:
            path = ROOT / "data/processed" / name / phase
            (runs if (path / "manifest.json").exists() else missing).append(path)
    jobs = []
    frames = []
    for path in runs:
        m = load_json(path / "manifest.json")
        assert (
            not m["holdout_accessed"]
            and m["last_mark"] == "2024-12-31"
            and m["sessions"] == 1212
        )
        for name in m["results"]:
            assert (
                sha256_file(path / name / "nav.parquet")
                == m["files"][f"{name}/nav.parquet"]
            )
            jobs.append((path.parent, path.name, name))
        frame = pd.read_csv(path / "summary.csv").assign(replay_group=path.parent.name)
        frame["case_name"] = frame.strategy
        frame["strategy"] = [
            case_uid(path.parent.name, path.name, name) for name in frame.case_name
        ]
        frames.append(frame)
    liq.LIQUIDITY = liq.daily_liquidity()
    with ProcessPoolExecutor(
        max_workers=16, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        pieces = list(pool.map(liq.footprint, jobs))
    for job, (stats, _) in zip(jobs, pieces, strict=True):
        stats["strategy"] = case_uid(job[0].name, job[1], job[2])
    footprint = pd.DataFrame([p[0] for p in pieces])
    daily = pd.DataFrame({stats["strategy"]: ret for stats, ret in pieces})
    assert (
        daily.shape[0] == 1212
        and not daily.isna().any().any()
        and daily.index.max() < pd.Timestamp("2025-01-01")
    )
    baseline_root = ROOT / "data/processed/a_share_pipeline_v6/ensemble"
    baseline_name = "rankx_pipeline_mix_ridge_gaussian_raw_vwap5d__balanced"
    # Discover the exact old reference directory from its frozen receipt.
    candidates = list(
        (ROOT / "data/processed/a_share_pipeline_v6").glob("*/manifest.json")
    )
    baseline = None
    for path in candidates:
        m = load_json(path)
        for name in m.get("results", {}):
            if "mix_ridge_gaussian_raw" in name and name.endswith("__balanced"):
                baseline_root, baseline_name = path.parent, name
                break
    if not (baseline_root / baseline_name / "nav.parquet").exists():
        path = ROOT / "data/processed/a_share_broad_v7/matrix"
        baseline_root, baseline_name = (
            path,
            "rankx_broad_enhanced_vwap5d__dual_hysteresis",
        )
    rec = load_json(baseline_root / "manifest.json")
    basepath = baseline_root / baseline_name / "nav.parquet"
    assert sha256_file(basepath) == rec["files"][f"{baseline_name}/nav.parquet"]
    b = pd.read_parquet(basepath, columns=["trade_date", "return"])
    baseline = pd.Series(b["return"].to_numpy(), index=pd.to_datetime(b.trade_date))
    uncertainty = (
        active_uncertainty(daily, baseline).rename_axis("strategy").reset_index()
    )
    summary = pd.concat(frames, ignore_index=True)
    assert summary.strategy.is_unique and len(summary) == len(jobs)
    calculated = np.sqrt(252) * daily.mean() / daily.std(ddof=1)
    np.testing.assert_allclose(
        summary.sharpe, summary.strategy.map(calculated), rtol=0, atol=1e-12
    )
    result = (
        summary.merge(footprint, on="strategy", validate="one_to_one")
        .merge(uncertainty, on="strategy", validate="one_to_one")
        .sort_values("sharpe", ascending=False)
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "comparison.csv", index=False)
    daily.to_parquet(OUTPUT / "daily_returns.parquet")
    simultaneous_sharpe_intervals(daily).rename_axis("strategy").reset_index().to_csv(
        OUTPUT / "sharpe_uncertainty.csv", index=False
    )
    compare_benchmarks(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet",
        runs,
        OUTPUT / "excess.csv",
    )
    excess = pd.read_csv(OUTPUT / "excess.csv", dtype={"period": str})
    excess["case_name"] = excess.strategy
    excess["strategy"] = [
        case_uid(g, p, n)
        for g, p, n in zip(
            excess.replay_group, excess.phase, excess.case_name, strict=True
        )
    ]
    excess.to_csv(OUTPUT / "excess.csv", index=False)
    receipt = {
        "protocol": "sharpe15_research_v13",
        "holdout_used_for_model_or_selection": False,
        "research_sessions": 1212,
        "research_end": "2024-12-31",
        "completed_replays": len(result),
        "target_sharpe": 1.5,
        "best_sharpe": float(result.sharpe.max()),
        "target_reached": bool(result.sharpe.ge(1.5).any()),
        "reference": baseline_name,
        "reference_manifest_sha256": sha256_file(baseline_root / "manifest.json"),
        "unfinished_groups": [str(p.relative_to(ROOT)) for p in missing],
        "manifests": {
            str(p.relative_to(ROOT)): sha256_file(p / "manifest.json") for p in runs
        },
        "files": {
            name: sha256_file(OUTPUT / name)
            for name in [
                "comparison.csv",
                "daily_returns.parquet",
                "excess.csv",
                "sharpe_uncertainty.csv",
            ]
        },
        "runner_sha256": sha256_file(Path(__file__)),
    }
    scratch = OUTPUT / "manifest.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n")
    scratch.replace(OUTPUT / "manifest.json")
    print(
        result[
            [
                "strategy",
                "sharpe",
                "cagr",
                "max_drawdown",
                "annual_gross_turnover",
                "mean_holdings",
                "sharpe_2020_22",
                "sharpe_2023_24",
            ]
        ]
        .head(15)
        .to_string(index=False),
        flush=True,
    )
    print("Completed", len(result), "missing", len(missing), flush=True)


if __name__ == "__main__":
    run()
