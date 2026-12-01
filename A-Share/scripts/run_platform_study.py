"""Replay every prespecified stock recipe; paired portfolio and friction diagnostics."""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import require_sealed_research_policy
import run_close1d_research_replay as replay
from fit_platform_study import recipes
from export_platform_batch import export

CONFIG = ROOT / "config/feature_platform_v28.yaml"
OUTPUT = ROOT / "data/processed/a_share_platform_study_v28"


def design():
    names = []
    for job in recipes():
        if job["model"] == "factor":
            names.extend(
                [job["feature"] + "_direction_equal", job["feature"] + "_ic_weight"]
            )
        else:
            names.append(job["name"])
    names.extend(
        [
            "ensemble_linear",
            "ensemble_bagging",
            "ensemble_boosting",
            "ensemble_balanced",
        ]
    )
    # The single-model boosting ensemble is identical and is retained as an exact control.
    rows = []
    representative = {
        f"{f}_{m}" for f in ("base", "pool") for m in ("ridge", "rf", "xgboost")
    }
    for name in names:
        variants = {"reference": {}}
        if name in representative:
            variants.update(
                band_edge={"trade_to_band_edge": True},
                liquid100m={"minimum_amount_20d": 100000000},
                smooth20={"smooth_impact_bps": 20},
            )
        if name in {"pool_ridge", "pool_rf", "pool_xgboost"}:
            variants.update(
                smooth40={"smooth_impact_bps": 40},
                spread_stress={"half_spread_tick_floor": 1.0},
                name_cap={"max_account_name_weight": 0.015},
            )
        for variant, settings in variants.items():
            rows.append(
                dict(
                    model=name,
                    variant=variant,
                    strategy=f"rankx_v28_{name}__{variant}",
                    source=f"rankx_platform_{name}",
                    settings=settings,
                )
            )
    return names, rows


def run(workers, batch_size, only_batch=None):
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    output = OUTPUT / "backtest_full_v2"
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "previous_report.md.gz").exists():
        (output / "previous_report.md.gz").write_bytes(
            gzip.compress((ROOT / "PROJECT.md").read_bytes(), mtime=0)
        )
    names, rows = design()
    pd.DataFrame(rows).drop(columns="settings").to_csv(
        output / "design.csv", index=False
    )
    reference = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    fingerprint = {
        "config_sha256": sha256_file(CONFIG),
        "fit_protocol_sha256": sha256_file(OUTPUT / "protocol.json"),
        "holdout_accessed": False,
        "cases": len(rows),
        "batch_size": batch_size,
        "fixed_before_replay": True,
        "runner_sha256": sha256_file(Path(__file__)),
    }
    protocol = output / "protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_text()) == fingerprint
    else:
        protocol.write_text(json.dumps(fingerprint, indent=2) + "\n")
    replay.DAILY = ROOT / cfg["daily"]
    for b, left in enumerate(range(0, len(names), batch_size)):
        if only_batch is not None and b != only_batch:
            continue
        selected = set(names[left : left + batch_size])
        root = output / f"batch_{b:02d}"
        if (root / "runs/manifest.json").exists():
            continue
        root.mkdir(parents=True, exist_ok=True)
        scores = root / "scores"
        export(sorted(selected), scores)
        policies = {}
        for row in rows:
            if row["model"] in selected:
                policies[row["strategy"]] = {
                    "source": row["source"],
                    **reference["base"],
                    **reference["buffer_on"],
                    "volatility_weight_power": 1,
                    "exposure_mode": "external_ridge",
                    "fee_scope": "child",
                    "expire_window_orders": True,
                    "execution_cash_mode": "window_start",
                    "average_fill_price": True,
                    "half_spread_tick_floor": 0.5,
                    **row["settings"],
                }
        (root / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
        if not (root / "market/manifest.json").exists():
            args = [
                sys.executable,
                str(ROOT / "scripts/stage_close1d_research_replay.py"),
                "--output",
                str(root / "market"),
                "--daily",
                str(ROOT / cfg["daily"]),
                "--reuse-market",
                str(ROOT / "data/processed/a_share_complete_decisions_v27/market"),
                "--screened-scores",
                str(scores),
                "--depth",
                "6000",
                "--normalize-scores",
                "--complete-decisions",
                "--workers",
                str(workers),
            ]
            for name in sorted(selected):
                args.extend(["--strategy", f"rankx_platform_{name}"])
            subprocess.run(args, cwd=ROOT, check=True)
        print("Replay batch", b, "cases", len(policies), flush=True)
        replay.run(
            root / "market",
            root / "runs",
            workers,
            ROOT / reference["execution"]["listing_notices"],
            slippage="vwap_with_impact",
            st_exit_discount_bps=50,
            portfolio_config=root / "policies.yaml",
            external_exposure=ROOT / reference["external_exposure"],
        )
    print(
        (
            "All replay batches complete"
            if only_batch is None
            else f"Replay batch {only_batch} complete"
        ),
        len(rows) if only_batch is None else "",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--batch", type=int)
    a = p.parse_args()
    run(a.workers, a.batch_size, a.batch)
