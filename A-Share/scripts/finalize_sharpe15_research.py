"""Freeze the reviewed research candidate and combine scoped audit receipts."""

from collections import defaultdict
import json
import sys
import importlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json
from summarize_sharpe_research import OUTPUT

CASE = "rankx_aligned_old_defensive_vwap5d__cap05_external_ridge"
REPLAY = ROOT / "data/processed/a_share_market_exposure_v21/timing"


def run():
    snapshot = load_json(OUTPUT / "manifest.json")
    assert (
        snapshot["unfinished_groups"] == []
        and snapshot["target_reached"]
        and snapshot["completed_replays"] == 778
    )
    expected = defaultdict(int)
    scoped = defaultdict(dict)
    for relative, digest in snapshot["manifests"].items():
        path = ROOT / relative
        assert sha256_file(path / "manifest.json") == digest
        m = load_json(path / "manifest.json")
        owner = (
            "a_share_broad_v7"
            if path.parent.name == "a_share_trend_v7"
            else path.parent.name
        )
        expected[owner] += len(m["results"])
        scoped[owner][relative] = digest
    evidence = {}
    fills = 0
    for owner, cases in expected.items():
        path = ROOT / "data/processed" / owner / "audit.json"
        m = load_json(path)
        assert m["runs"] == cases and not m["holdout_accessed"]
        fills += m["fills_checked"]
        evidence[owner] = {
            "cases": cases,
            "fills": m["fills_checked"],
            "audit_sha256": sha256_file(path),
            "current_replay_manifests": scoped[owner],
        }
    clocks = load_json(OUTPUT / "clock_audit.json")
    assert clocks["cases"] == sum(expected.values()) - 326 - 84
    audit = {
        "cases": sum(expected.values()),
        "fills_checked": fills,
        "clock_checked_cases": clocks["cases"],
        "clock_checked_orders": clocks["orders"],
        "legacy_clock_cases": 410,
        "holdout_used_for_model_or_selection": False,
        "evidence": evidence,
        "clock_audit_sha256": sha256_file(OUTPUT / "clock_audit.json"),
        "discarded_prototypes": [
            "a_share_stock_gates_v17",
            "a_share_stock_gates_v17_corrected",
            "a_share_stock_gates_v17_raw/gates",
        ],
        "note": "Earlier scoped audit receipts are retained; their immutable replay snapshots are also included here. Prototype gate failures are excluded from accepted strategy results.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    m = load_json(REPLAY / "manifest.json")
    model_root = ROOT / "data/processed/a_share_execution_window_scores_v8"
    model = load_json(model_root / "manifest.json")
    controller_root = ROOT / "data/processed/a_share_market_exposure_scores_v21"
    controller = load_json(controller_root / "manifest.json")
    policy = m["portfolios"][CASE]
    model_artifacts = load_json(OUTPUT / "models/manifest.json")
    inference_audit = load_json(OUTPUT / "selected_inference_audit.json")
    assert model_artifacts["stock_prediction_max_abs_error"] == 0
    assert (
        inference_audit["stock_prediction_max_abs_error"] == 0
        and inference_audit["stock_postprocess_max_abs_error"] == 0
    )
    for name, record in inference_audit["exact_account_ledger_reproduction"].items():
        assert record["original_sha256"] == record["reproduced_sha256"]
    recipe = {
        "protocol": "close5d_selected_sharpe15_research_v1",
        "status": "research-selected; independent holdout not evaluated",
        "calendar_timezone": "Asia/Shanghai",
        "model_artifacts": {
            "root": str((OUTPUT / "models").relative_to(ROOT)),
            "manifest_sha256": sha256_file(OUTPUT / "models/manifest.json"),
            "inference_audit_sha256": sha256_file(
                OUTPUT / "selected_inference_audit.json"
            ),
        },
        "research": {
            "train": "2010-01-04 through matured labels known before 2020-01-01",
            "evaluation": "2020-01-02 through 2024-12-31, all 1212 sessions",
            "holdout_start": "2025-01-01",
            "holdout_used_for_fitting_selection_or_performance": False,
        },
        "stock_model": {
            "input": "61 same-day eligible-stock RankX factors after same-day median filling, all-empty=0, signed infinities preserved before ranking",
            "input_time": "signal day close",
            "prepared_input": "data/processed/a_share_close1d_seasoned_inputs_v1",
            "rank_numeric_precision": "normalize ranks in float64 then cast to float32, risk penalty in float64",
            "label": "adjusted 14:50-15:00 VWAP at t+6 / t+1 minus 1",
            "label_known": "t+7 conservative session",
            "objective": "squared error on same-training-day median-demeaned five-day returns",
            "common_training_rows": model["training_rows"],
            "parameters": model["parameters"],
            "postprocess": "Rank(prediction) - 0.65 * mean(Rank(vol60),Rank(downside_vol60),Rank(residual_vol60))",
            "score_root": str(model_root.relative_to(ROOT)),
            "score_column": "old_defensive_score",
            "manifest_sha256": sha256_file(model_root / "manifest.json"),
        },
        "market_controller": {
            "input_time": "signal day close",
            "features": controller["context_columns"],
            "target": controller["target"],
            "training_dates": controller["training_dates"],
            "last_label_known": controller["last_label_known"],
            "ridge_alpha": controller["ridge_alpha"],
            "preprocess": "training median and training mean/std; clip z to [-8,8]",
            "exposure": "0.2 + 0.8 * clip((forecast-train_prediction_q25)/(q75-q25),0,1)",
            "calibration": controller["calibration"]["external_ridge"],
            "root": str(controller_root.relative_to(ROOT)),
            "manifest_sha256": sha256_file(controller_root / "manifest.json"),
            "reconstruction_audit_sha256": sha256_file(
                controller_root / "reconstruction_audit.json"
            ),
        },
        "portfolio": policy,
        "execution": {
            "reference": "entry day 14:45",
            "order_submission": "entry day 14:49",
            "window": ["14:50", "14:55"],
            "initial_cash_cny": 100000000,
            "slippage": "vwap_with_impact",
            "fees": "historical date and venue commission/stamp/transfer schedules",
            "constraints": "T+1, known ST/delisting/halt/IPO restrictions, locked limits, board lots, positive actual window turnover, partial fills and real cash",
            "source": str((REPLAY.parent / "timing_market").relative_to(ROOT)),
            "listing_notices": "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
            "st_exit_discount_bps": 50,
        },
        "performance": m["results"][CASE],
        "limitations": {
            "training_and_execution_windows_differ": True,
            "strict_five_minute_training_target_best_sharpe": 1.495,
            "twice_slippage_coefficient_sharpe": 1.493,
            "no_independent_holdout_claim": True,
            "bootstrap_family_only": "Current archived cases; earlier manual research is not fully represented.",
        },
        "evidence": {
            "replay_manifest_sha256": sha256_file(REPLAY / "manifest.json"),
            "comparison_sha256": sha256_file(OUTPUT / "comparison.csv"),
            "audit_sha256": sha256_file(OUTPUT / "audit.json"),
        },
    }
    config = ROOT / "config/close5d_selected_sharpe15.yaml"
    config.write_text(yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True))
    portfolio = ROOT / "config/close5d_selected_sharpe15_portfolio.yaml"
    portfolio.write_text(yaml.safe_dump({CASE: policy}, sort_keys=False))
    environment_path = OUTPUT / "models/environment.json"
    if not environment_path.exists():
        packages = {}
        for distribution, module_name in {
            "numpy": "numpy",
            "pandas": "pandas",
            "pyarrow": "pyarrow",
            "scipy": "scipy",
            "scikit-learn": "sklearn",
            "xgboost": "xgboost",
            "matplotlib": "matplotlib",
            "pytest": "pytest",
        }.items():
            try:
                packages[distribution] = {
                    "version": version(distribution),
                    "source": "distribution metadata",
                }
            except PackageNotFoundError:
                module = importlib.import_module(module_name)
                packages[distribution] = {
                    "version": str(getattr(module, "__version__", "unknown")),
                    "source": "module version; distribution metadata absent",
                }
        environment_path.write_text(
            json.dumps(
                {
                    "python": sys.version,
                    "packages": packages,
                    "rank_precision": "normalize in float64, cast prediction ranks to float32, risk mean in float64",
                },
                indent=2,
            )
            + "\n"
        )
    release = {
        "candidate": CASE,
        "research_only": True,
        "config_sha256": sha256_file(config),
        "portfolio_sha256": sha256_file(portfolio),
        "summary_manifest_sha256": sha256_file(OUTPUT / "manifest.json"),
        "audit_sha256": sha256_file(OUTPUT / "audit.json"),
        "report_sha256": sha256_file(ROOT / "PROJECT.md"),
        "environment_sha256": sha256_file(environment_path),
        "model_manifest_sha256": sha256_file(OUTPUT / "models/manifest.json"),
        "inference_audit_sha256": sha256_file(OUTPUT / "selected_inference_audit.json"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "candidate_release.json").write_text(json.dumps(release, indent=2) + "\n")
    print(
        audit["cases"],
        audit["fills_checked"],
        recipe["performance"]["sharpe"],
        flush=True,
    )


if __name__ == "__main__":
    run()
