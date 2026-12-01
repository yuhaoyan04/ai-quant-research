"""Replace raw-direction equal weighting for the close1d candidate comparison."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
import yaml

from quant_research.close1d_baselines import load_study, score_output
from quant_research.close1d_preprocessing import CONFIG, write_partition
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.robustness import circular_block_bootstrap_mean


CANDIDATES = ROOT / "config/close1d_baseline_candidates.yaml"


def direction_weights(mean_train_ic: np.ndarray, valid_days: np.ndarray) -> np.ndarray:
    """Keep the training IC sign and assign the same magnitude to active factors."""
    if not len(mean_train_ic) or mean_train_ic.shape != valid_days.shape:
        raise ValueError("Expected matching factor IC and valid-day vectors")
    if not np.isfinite(mean_train_ic[valid_days > 0]).all():
        raise ValueError("Nonfinite IC for a factor with valid training days")
    return np.sign(np.where(valid_days > 0, mean_train_ic, 0.0)) / len(mean_train_ic)


def read_verified(root: Path, receipt: dict) -> pa.Table:
    path = root / receipt["path"]
    checked_hash(path, receipt["sha256"])
    return pq.ParquetFile(path).read()


def run(experiment: Path, candidates: Path, threads: int) -> None:
    setup = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(candidates.read_text(encoding="utf-8"))
    inputs = (ROOT / setup["prepared_research"]).resolve()
    original = (ROOT / cfg["original_run"]).resolve()
    output = (ROOT / cfg["output"]).resolve()
    if any(output == path or output in path.parents or path in output.parents for path in (inputs, original)):
        raise ValueError("Use a separate output directory")
    source_manifest = inputs / "manifest.json"
    study_manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    old = {name: json.loads((original / f"{name}.json").read_text(encoding="utf-8"))
           for name in ("composites", "fitted")}
    input_hash = sha256_file(source_manifest)
    if (study_manifest["config_sha256"] != sha256_file(experiment)
            or study_manifest["target"] != "close1d" or study_manifest["holdout_materialized"]
            or any(int(year) >= int(study_manifest["holdout_start_inclusive"][:4])
                   for year in study_manifest["partitions"])
            or any(receipt["input_manifest_sha256"] != input_hash or receipt["holdout_accessed"]
                   for receipt in old.values())):
        raise ValueError("Expected matching research-only close1d inputs")
    if (cfg["composites"] != ["direction_equal", "ic_weight"]
            or cfg["fitted"] != ["ols", "ridge", "rf", "xgboost"]):
        raise ValueError("Expected the directional close1d candidate list")
    factors = study_manifest["factor_columns"]
    minimum = setup["scoring"]["minimum_stocks_per_ic"]
    transforms = study_manifest["transforms"]

    def process(transform: str) -> tuple[str, dict]:
        study = load_study(inputs, study_manifest, transform)
        receipts = {}
        for fold, split in study_manifest["folds"].items():
            prior = old["composites"]["partitions"][transform][fold]
            table = read_verified(original, prior["weights"])
            if table["factor"].to_pylist() != factors or prior["training_rows"] != split["train"]["eligible_rows"]:
                raise ValueError(f"Training IC weights do not match {transform}/{fold}")
            weights = direction_weights(table["mean_train_ic"].to_numpy(), table["training_ic_days"].to_numpy())
            cutoff = np.datetime64(split["test"]["start_inclusive"])
            first = int(np.searchsorted(study.dates, cutoff))
            path = Path(transform) / f"fold={fold}"
            score = study.x[first:] @ weights
            receipt = score_output(output, path, {"direction_equal": score}, study, first, split["test"], minimum)
            table = table.select(["factor", "mean_train_ic", "training_ic_days"])
            table = table.append_column("direction_equal", pa.array(weights))
            receipt["weights"] = write_partition(output, str(path / "weights.parquet"), table)
            receipt["training_rows"] = prior["training_rows"]
            receipts[fold] = receipt
            print(f"{transform} {fold}: direction-aligned scores", flush=True)
        return transform, receipts

    with exclusive_lock(output / ".run.lock"), threadpool_limits(limits=threads, user_api="blas"):
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            raise FileExistsError(manifest_path)
        with ThreadPoolExecutor(max_workers=len(transforms)) as pool:
            parts = dict(pool.map(process, transforms))
        bootstrap = setup["scoring"]["bootstrap"]
        shared = setup["research"]["shared_test_start"]
        summary_rows, comparisons = [], []

        def interval(delta: pd.Series) -> dict:
            draws = circular_block_bootstrap_mean(delta.to_numpy(), bootstrap["block_trading_days"],
                                                  bootstrap["samples"], bootstrap["seed"])
            low, high = np.quantile(draws, [0.025, 0.975])
            return {"delta_mean_rank_ic": delta.mean(), "delta_ci_low": low, "delta_ci_high": high}

        for fold in study_manifest["folds"]:
            columns, diagnostics = [], []
            for transform in transforms:
                aligned = read_verified(output, parts[transform][fold]["daily_ic"]).to_pandas().set_index("date")
                composite, fitted = (
                    read_verified(original, old[kind]["partitions"][transform][fold]["daily_ic"])
                    .to_pandas().set_index("date") for kind in ("composites", "fitted")
                )
                for frame in (composite, fitted):
                    if not frame[["market_stocks", "scorable_stocks"]].equals(aligned[["market_stocks", "scorable_stocks"]]):
                        raise ValueError(f"Test dates or counts differ in {transform}/{fold}")
                active = pd.concat([aligned[["direction_equal"]], composite[["ic_weight"]], fitted[cfg["fitted"]]],
                                   axis=1).add_prefix(f"{transform}_")
                columns.append(active)
                diagnostics.append(composite["equal_weight"].rename(f"{transform}_raw_equal"))
            daily = pd.concat(columns, axis=1)
            legacy = pd.concat(diagnostics, axis=1)
            for period, values in (("full", daily), ("shared_2024", daily.loc[daily.index >= shared])):
                common = values.dropna()
                for name, column in common.items():
                    std = column.std(ddof=1)
                    summary_rows.append({"fold": fold, "period": period, "candidate": name,
                                         "mean_rank_ic": column.mean(), "daily_icir": column.mean() / std if std > 0 else np.nan,
                                         "positive_ic_fraction": (column > 0).mean(), "effective_days": len(common),
                                         **interval(column - common[cfg["reference"]])})
                for transform in transforms:
                    aligned = common[f"{transform}_direction_equal"]
                    pairs = {
                        "direction_equal_minus_raw_equal": aligned - legacy[f"{transform}_raw_equal"].reindex(common.index),
                        "ic_weight_minus_direction_equal": common[f"{transform}_ic_weight"] - aligned,
                    }
                    for name, delta in pairs.items():
                        comparisons.append({"fold": fold, "period": period, "transform": transform, "comparison": name,
                                            "effective_days": int(delta.notna().sum()), **interval(delta.dropna())})

        artifacts = {}
        for name, rows in (("summary", summary_rows), ("direction_comparisons", comparisons)):
            artifacts[name] = write_partition(output, f"{name}.parquet", pa.Table.from_pylist(rows))
        receipt = {
            **cfg, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "code_sha256": sha256_file(Path(__file__)), "candidate_config_sha256": sha256_file(candidates),
            "input_manifest_sha256": input_hash, "holdout_accessed": False,
            "original_receipts": {name: sha256_file(original / f"{name}.json") for name in old},
            "partitions": parts, "artifacts": artifacts,
        }
        partial = manifest_path.with_suffix(".partial")
        partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        partial.replace(manifest_path)
    print(f"Published revised candidate comparison to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=CONFIG)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("At least one thread is required")
    run(args.experiment, args.candidates, args.threads)


if __name__ == "__main__":
    main()
