"""Replay paired label and conditional quantile models under identical real constraints."""

import argparse
from pathlib import Path
import json
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from run_close5d_framework_matrix import stage
from run_close1d_research_replay import run as replay
from stage_close1d_research_replay import load_json

CONFIG = ROOT / "config/close5d_execution_window_v8.yaml"


def run(phase, workers=24):
    cfg = yaml.safe_load(CONFIG.read_text())
    root = ROOT / cfg["output"]
    source = ROOT / cfg["sources"][phase]
    available = list(load_json(source / "manifest.json")["strategies"])
    names = cfg.get("signals", {}).get(phase, available)
    if not names or set(names) - set(available):
        raise ValueError("Unknown configured score subset")
    market = root / f"{phase}_market"
    if (root / phase / "manifest.json").exists():
        return
    stage([source], market, cfg["execution"], workers, names)
    policies = {
        f"{name}__{variant}": {"source": name, **cfg["base"], **settings}
        for name in names
        for variant, settings in cfg["variants"].items()
    }
    spec = root / f"{phase}.yaml"
    spec.write_text(yaml.safe_dump(policies, sort_keys=False))
    replay(
        market,
        root / phase,
        workers,
        ROOT / cfg["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=spec,
        external_exposure=(
            ROOT / cfg["external_exposure"] if cfg.get("external_exposure") else None
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--config", type=Path, default=CONFIG)
    a = p.parse_args()
    CONFIG = a.config
    run(a.phase, a.workers)
