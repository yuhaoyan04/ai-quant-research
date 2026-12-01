"""Fit a small, fixed family of research-only vwap5d model variants."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml

from quant_research.ingest import ROOT

CONFIG = ROOT / "config/close5d_sharpe_models.yaml"
RESULT = ROOT / "data/processed/a_share_sharpe_scores_v4"


def run(config: Path, output: Path, threads: int, selected: set[str] | None = None) -> None:
    c = yaml.safe_load(config.read_text(encoding="utf-8"))
    if selected and (selected - c["models"].keys()):
        raise ValueError("Unknown model variant")
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": str(threads)}
    running = []
    for name, model in c["models"].items():
        target = output / name
        if (selected and name not in selected) or (target / "manifest.json").exists():
            continue
        spec = output / f"{name}.yaml"
        spec.write_text(yaml.safe_dump({"name": name, **model}, sort_keys=False), encoding="utf-8")
        sector = model["factor_set"] == "sector"
        config_path = c["archive_input"] if sector else c["base_input"]
        args = [sys.executable, str(ROOT / "scripts/fit_close1d_screened_rf.py"), "--config", str(ROOT / config_path),
                "--output", str(target), "--threads", str(threads), "--transform", "rankx", "--target", "vwap5d",
                "--methods", model["method"], "--model-spec", str(spec)]
        if sector:
            args.extend(("--factor-config", str(ROOT / c["sector_factors"])))
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            running.append((name, subprocess.Popen(args, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)))
    failures = [name for name, proc in running if proc.wait()]
    if failures:
        raise RuntimeError(f"Training failed for {', '.join(failures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=RESULT)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--variant", action="append")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use at least one thread")
    run(args.config, args.output, args.threads, set(args.variant) if args.variant else None)
