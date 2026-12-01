"""Audit the exact pre-order information clocks for every v23 replay."""

from concurrent.futures import ProcessPoolExecutor
import json
import argparse
import multiprocessing
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from run_framework_transfer import CONFIG


def inspect(path):
    o = pd.read_parquet(
        path,
        columns=["trade_date", "reference_at", "submitted_at", "signal_date", "side"],
    )
    days = pd.to_datetime(o.trade_date)
    ref, submitted = pd.to_datetime(o.reference_at), pd.to_datetime(o.submitted_at)
    assert days.lt(pd.Timestamp("2025-01-01")).all()
    assert (
        ref.ge(days).all() and ref.le(days + pd.Timedelta(hours=14, minutes=45)).all()
    )
    assert submitted.eq(days + pd.Timedelta(hours=14, minutes=49)).all()
    assert ref.le(submitted).all()
    buy = o.side.eq("buy")
    assert pd.to_datetime(o.loc[buy, "signal_date"]).lt(days[buy]).all()
    return len(o)


def run():
    root = ROOT / yaml.safe_load(CONFIG.read_text())["output"]
    paths, hashes = [], {}
    for phase in ["factorial", "controllers", "stress"]:
        m = json.loads((root / phase / "manifest.json").read_text())
        hashes[phase] = sha256_file(root / phase / "manifest.json")
        for name in m["portfolios"]:
            path = root / phase / name / "orders.parquet"
            assert sha256_file(path) == m["files"][f"{name}/orders.parquet"]
            paths.append(path)
    assert len(paths) == 216
    with ProcessPoolExecutor(
        max_workers=16, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        orders = sum(pool.map(inspect, paths))
    evidence = dict(
        cases=len(paths),
        orders=orders,
        phase_manifests=hashes,
        checks=[
            "previous_day_stock_signal",
            "reference_no_later_than_1445",
            "submitted_1449_before_1450_window",
            "no_2025_orders",
        ],
        runner_sha256=sha256_file(Path(__file__)),
    )
    (root / "clock_audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(evidence, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    CONFIG = parser.parse_args().config.resolve()
    run()
