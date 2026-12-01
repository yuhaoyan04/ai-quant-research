"""Run causal 09:40-09:45 execution with a completed 09:35 quote reference."""

import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import yaml

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from run_close5d_framework_matrix import stage
from run_close1d_research_replay import run as replay
from stage_close1d_research_replay import load_json

CONFIG = ROOT / "config/close5d_morning_v9.yaml"


def opening_points(cfg):
    root = ROOT / cfg["output"]
    dest = root / "points.parquet"
    receipt = root / "points.json"
    labels = ROOT / cfg["labels"]
    m = load_json(labels / "manifest.json")
    assert not m["holdout_accessed"] and m["window"] == ["09:40", "09:45"]
    if receipt.exists():
        r = load_json(receipt)
        assert (
            r["label_manifest_sha256"] == sha256_file(labels / "manifest.json")
            and sha256_file(dest) == r["sha256"]
        )
        return dest
    pa.set_cpu_count(8)
    columns = [
        "security_id",
        "trade_date",
        "decision_quote",
        "decision_time",
        "prefix_zero",
        "low",
        "high",
        "shares",
        "amount",
        "quote_valid",
        "trades_valid",
    ]
    paths = [str(labels / c["path"]) for c in m["chunks"]]
    points = (
        ds.dataset(paths, format="parquet")
        .to_table(
            columns=columns, filter=ds.field("trade_date") >= pd.Timestamp("2020-01-01")
        )
        .to_pandas()
    )
    assert not points.duplicated(
        ["security_id", "trade_date"]
    ).any() and points.trade_date.max() < pd.Timestamp("2025-01-01")
    dest.parent.mkdir(parents=True, exist_ok=True)
    points.to_parquet(dest, index=False)
    scratch = receipt.with_suffix(".partial")
    scratch.write_text(
        json.dumps(
            {
                "label_manifest_sha256": sha256_file(labels / "manifest.json"),
                "sha256": sha256_file(dest),
                "rows": len(points),
            }
        )
        + "\n"
    )
    scratch.replace(receipt)
    return dest


def run(phase, workers):
    cfg = yaml.safe_load(CONFIG.read_text())
    root = ROOT / cfg["output"]
    if (root / phase / "manifest.json").exists():
        return
    source = ROOT / cfg["sources"][phase]
    names = list(load_json(source / "manifest.json")["strategies"])
    base = root / f"{phase}_base"
    stage([source], base, cfg["execution"], workers, names)
    market = root / f"{phase}_market"
    if not (market / "manifest.json").exists():
        point_file = opening_points(cfg)
        points = pd.read_parquet(point_file)
        frame = pd.read_parquet(base / "market.parquet")
        replaced = [c for c in points.columns if c not in ["security_id", "trade_date"]]
        frame = frame.drop(columns=[c for c in replaced if c in frame])
        frame = frame.merge(
            points, on=["security_id", "trade_date"], how="left", validate="one_to_one"
        )
        frame["prefix_zero"] = frame.prefix_zero.fillna(False).astype(bool)
        market.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(market / "market.parquet", index=False)
        shutil.copyfile(base / "targets.parquet", market / "targets.parquet")
        m = load_json(base / "manifest.json")
        m["execution_window"] = ["09:40", "09:45"]
        m["decision_observation_time"] = "09:35"
        m["opening_points_sha256"] = sha256_file(point_file)
        m["base_manifest_sha256"] = sha256_file(base / "manifest.json")
        m["files"] = {
            name: sha256_file(market / name)
            for name in ["market.parquet", "targets.parquet"]
        }
        (market / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    portfolios = {
        f"{name}__{variant}": {
            "source": name,
            **cfg["base"],
            **settings,
            "morning_window": True,
        }
        for name in names
        for variant, settings in cfg["variants"].items()
    }
    spec = root / f"{phase}.yaml"
    spec.write_text(yaml.safe_dump(portfolios, sort_keys=False))
    replay(
        market,
        root / phase,
        workers,
        ROOT / cfg["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=spec,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["mean", "risk", "gap", "flow"], required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    run(a.phase, a.workers)
