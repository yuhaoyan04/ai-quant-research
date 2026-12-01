"""Paired rich factor replay, preserving frozen execution and old controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import gzip
import json
import subprocess
import sys
import pandas as pd
import pyarrow.parquet as pq
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.research_boundary import require_sealed_research_policy
import run_close1d_research_replay as replay
from fit_model_attribution import CFG, CONFIG, P, write_json


def design():
    protocol = json.loads((P / "protocol.json").read_text())
    names = [j["name"] for j in protocol["jobs"]]
    names += [n + "_smooth" for n in CFG["smoothing"]["apply_to"]]
    names += ["full_fixed_ensemble", "base_xgboost", "full_xgboost"]
    rows = []
    for name in names:
        variants = {"reference": {}}
        if name in CFG["portfolio_band_edge"]:
            variants["band_edge"] = {"trade_to_band_edge": True}
        if name in CFG["stress_models"]:
            for k in CFG["stress_impact_bps"]:
                variants[f"smooth{k}"] = {"smooth_impact_bps": k}
        for variant, settings in variants.items():
            rows.append(
                dict(
                    model=name,
                    variant=variant,
                    strategy=f"rankx_attr_{name}__{variant}",
                    source=f"rankx_attr_{name}",
                    settings=settings,
                )
            )
    assert len(names) == 27 and len(rows) == 36
    return names, rows


def export(names, output):
    if (output / "manifest.json").exists():
        return
    source = P / "scores"
    m = json.loads((source / "manifest.json").read_text())
    path = source / m["scores"]["path"]
    assert sha(path) == m["scores"]["sha256"]
    t = pq.ParquetFile(path).read(
        columns=[
            "security_id",
            "trade_date",
            "instrument_id",
            "available_date",
            *[n + "_score" for n in names],
        ]
    )
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, output / "scores.parquet", compression="zstd")
    meta = {
        k: m[k]
        for k in (
            "minimum_listing_age_days",
            "listing_notices_sha256",
            "listing_age_source_sha256",
        )
    }
    write_json(
        output / "manifest.json",
        dict(
            **meta,
            holdout_accessed=False,
            scores={"path": "scores.parquet", "sha256": sha(output / "scores.parquet")},
            strategies={f"rankx_attr_{n}": n + "_score" for n in names},
            outcomes_read=False,
            source_manifest_sha256=sha(source / "manifest.json"),
        ),
    )


def _batch_task(args):
    return run(*args)


def run(workers, batch_size, only=None, parallel=2):
    require_sealed_research_policy(CFG)
    b = P / "backtest"
    b.mkdir(parents=True, exist_ok=True)
    if not (b / "previous_report.md.gz").exists():
        (b / "previous_report.md.gz").write_bytes(
            gzip.compress((ROOT / "PROJECT.md").read_bytes(), mtime=0)
        )
    names, rows = design()
    design_frame = pd.DataFrame(rows).drop(columns="settings")
    if (b / "design.csv").exists():
        pd.testing.assert_frame_equal(pd.read_csv(b / "design.csv"), design_frame)
    else:
        design_frame.to_csv(b / "design.csv", index=False)
    fp = dict(
        config_sha256=sha(CONFIG),
        runner_sha256=sha(ROOT / "scripts/run_model_attribution.py"),
        score_manifest_sha256=sha(P / "scores/manifest.json"),
        cases=len(rows),
        holdout_accessed=False,
        batch_size=batch_size,
    )
    if (b / "protocol.json").exists():
        assert json.loads((b / "protocol.json").read_text()) == fp
    else:
        write_json(b / "protocol.json", fp)
    if only is None and parallel > 1:
        jobs = [
            (workers, batch_size, i, 1)
            for i in range((len(names) + batch_size - 1) // batch_size)
        ]
        with ProcessPoolExecutor(
            max_workers=parallel, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            list(pool.map(_batch_task, jobs))
        return
    reference = yaml.safe_load((ROOT / CFG["reference"]).read_text())
    replay.DAILY = ROOT / CFG["daily"]
    for i, left in enumerate(range(0, len(names), batch_size)):
        if only is not None and i != only:
            continue
        root = b / f"batch_{i:02d}"
        if (root / "runs/manifest.json").exists():
            continue
        root.mkdir(parents=True, exist_ok=True)
        selected = names[left : left + batch_size]
        export(selected, root / "scores")
        policies = {
            r["strategy"]: {
                "source": r["source"],
                **reference["base"],
                **reference["buffer_on"],
                "volatility_weight_power": 1,
                "exposure_mode": "external_ridge",
                "fee_scope": "child",
                "expire_window_orders": True,
                "execution_cash_mode": "window_start",
                "average_fill_price": True,
                "half_spread_tick_floor": 0.5,
                **r["settings"],
            }
            for r in rows
            if r["model"] in selected
        }
        (root / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
        if not (root / "market/manifest.json").exists():
            args = [
                sys.executable,
                str(ROOT / "scripts/stage_close1d_research_replay.py"),
                "--output",
                str(root / "market"),
                "--daily",
                str(ROOT / CFG["daily"]),
                "--reuse-market",
                str(
                    ROOT
                    / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market"
                ),
                "--screened-scores",
                str(root / "scores"),
                "--depth",
                "6000",
                "--normalize-scores",
                "--complete-decisions",
                "--workers",
                str(workers),
            ]
            for n in selected:
                args.extend(["--strategy", f"rankx_attr_{n}"])
            subprocess.run(args, cwd=ROOT, check=True)
        print("Replay batch", i, "cases", len(policies), flush=True)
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--batch", type=int)
    a = p.parse_args()
    run(a.workers, a.batch_size, a.batch)
