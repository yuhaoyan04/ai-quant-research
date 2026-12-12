"""Independent read-only audit of the B89/B91/B92/B98 saved forecasts.

Running this script writes only its audit report under
data/processed/a_share_strategy_development_v101/model_audit. Model inputs,
models, and saved predictions are opened read-only and never rewritten.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# Set conservative native thread defaults before NumPy/CatBoost imports.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor
from scipy.stats import rankdata
import yaml
from quant_research.strict_integrity import source_migrations


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = DATA / "a_share_strategy_development_v101/model_audit"
P81 = DATA / "a_share_research_v81"
F82 = DATA / "a_share_research_v82"
S88 = DATA / "a_share_final_evaluation_v88"
B89 = DATA / "a_share_development_v89"
B91 = DATA / "a_share_conditional_domain_v91"
B92 = DATA / "a_share_conditional_ridge_v92"
B98 = DATA / "a_share_ranking_loss_v98"
D84 = DATA / "a_share_research_v84"
WORKERS = 4
CHUNK_ROWS = 100_000
TARGETS = ("close5d", "open5d")
_HASH_CACHE: dict[Path, tuple[tuple[int, int, int], str]] = {}


def require(condition: Any, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def file_sha256(path: Path) -> str:
    path = path.resolve()
    before = path.stat()
    signature = (before.st_size, before.st_mtime_ns, before.st_ino)
    cached = _HASH_CACHE.get(path)
    if cached is not None and cached[0] == signature:
        return cached[1]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    after_signature = (after.st_size, after.st_mtime_ns, after.st_ino)
    require(signature == after_signature, f"File changed while hashing: {path}")
    result = digest.hexdigest()
    _HASH_CACHE[path] = (signature, result)
    return result


def verify_hashed_file_stats_unchanged() -> None:
    for path, (expected, _) in _HASH_CACHE.items():
        stat = path.stat()
        actual = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        require(actual == expected, f"Hashed input changed during audit: {path}")


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n")
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, (np.datetime64, pd.Timestamp)):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Missing required file: {path}")
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def load_array(path: Path, *, mmap: bool = True) -> np.ndarray:
    require(path.is_file(), f"Missing array: {path}")
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def train_rows(dates: np.ndarray, known: np.ndarray, finite_target: np.ndarray, cutoff: str) -> np.ndarray:
    cut = np.datetime64(cutoff, "ns")
    mask = (dates >= np.datetime64("2010-01-01", "ns"))
    mask &= dates < cut
    mask &= ~np.isnat(known)
    mask &= known < cut
    mask &= np.isfinite(finite_target)
    return np.flatnonzero(mask).astype(np.int64, copy=False)


def check_index_order(indices: np.ndarray, expected: np.ndarray, label: str) -> None:
    require(indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer), f"{label}: invalid training index shape/type")
    require(len(indices) > 0 and np.all(indices[1:] > indices[:-1]), f"{label}: training indices are not strictly increasing")
    require(np.array_equal(indices, expected), f"{label}: saved/rebuilt training indices do not match")


def daily_slices(dates: np.ndarray):
    if len(dates) == 0:
        return
    boundaries = np.flatnonzero(dates[1:] != dates[:-1]) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(dates)]
    for start, stop in zip(starts, stops):
        yield slice(int(start), int(stop))


def equal_date_weights(dates: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
    require(len(counts) > 0, "No rows for equal-date weights")
    return len(dates) / (len(counts) * counts[inverse])


def checked_source_hashes() -> dict[str, str]:
    source_files = {
        "research_keys": P81 / "inputs/keys.parquet",
        "close5d_y": P81 / "inputs/close5d.npy",
        "open5d_y": P81 / "inputs/open5d.npy",
        "research_rank_x": F82 / "inputs/rank.npy",
        "future_rank_x": S88 / "inputs/rank.npy",
        "future_keys": S88 / "inputs/keys.parquet",
        "factor_manifest": F82 / "inputs/manifest.json",
        "factor_selections": F82 / "selections.json",
        "research_domain": B91 / "research_domain.npy",
        "development_domain": B91 / "development_domain.npy",
        "eligible_v84": D84 / "eligible.npy",
        "target_fit_plan": B89 / "target_fit_plan.json",
        "domain_plan": B91 / "plan.json",
        "ridge_plan": B92 / "plan.json",
        "rank_plan": B98 / "plan.json",
        "catboost_config": ROOT / "config/final_evaluation_v88.yaml",
        "development_config": ROOT / "config/development_v89.yaml",
        "train_b89": ROOT / "scripts/fit_targets_v89.py",
        "train_b91": ROOT / "scripts/train_conditional_domain_v91.py",
        "train_b92": ROOT / "scripts/train_conditional_ridge_v92.py",
        "train_b98": ROOT / "scripts/train_ranking_loss_v98.py",
        "train_b91_domain_helper": ROOT / "scripts/prepare_development_v89.py",
        "rank_helper": ROOT / "src/quant_research/ranking_loss_v98.py",
        "training_row_helpers": ROOT / "src/quant_research/model_audit_v76.py",
        "integrity_helpers": ROOT / "src/quant_research/strict_integrity.py",
        "daily_group_helper": ROOT / "src/quant_research/close1d_baselines.py",
        "cache_helper": ROOT / "src/quant_research/local_cache_v82.py",
        "audit_script": Path(__file__).resolve(),
    }
    hashes: dict[str, str] = {}
    for name, path in source_files.items():
        require(path.is_file(), f"Missing source input {name}: {path}")
        hashes[name] = file_sha256(path)
    return hashes


def load_inputs() -> dict[str, Any]:
    keys = pd.read_parquet(P81 / "inputs/keys.parquet", columns=["trade_date", "known5"])
    dates = keys.trade_date.to_numpy(dtype="datetime64[ns]")
    known = keys.known5.to_numpy(dtype="datetime64[ns]")
    require(len(dates) > 0 and np.all(dates[1:] >= dates[:-1]), "Research keys are empty or unsorted")
    labels = {label: load_array(P81 / f"inputs/{label}.npy") for label in TARGETS}
    x = load_array(F82 / "inputs/rank.npy")
    future_x = load_array(S88 / "inputs/rank.npy")
    future_keys = pd.read_parquet(S88 / "inputs/keys.parquet", columns=["trade_date", "security_id"])
    domain = load_array(B91 / "research_domain.npy")
    require(x.ndim == 2 and x.shape[0] == len(dates) and x.shape[1] == 279, "F82 RankX shape mismatch")
    require(future_x.ndim == 2 and future_x.shape[0] == len(future_keys) and future_x.shape[1] == 279, "S88 RankX shape mismatch")
    require(len(domain) == len(dates) and domain.dtype == np.bool_, "B91 research domain shape/type mismatch")
    for label, y in labels.items():
        require(y.ndim == 2 and y.shape[0] == len(dates) and y.shape[1] >= 4, f"{label}: Y dimensions mismatch")
    return dict(keys=keys, dates=dates, known=known, labels=labels, x=x, future_x=future_x,
                future_keys=future_keys, domain=domain)


def check_cutoff(receipt: dict[str, Any], label: str, cutoff: str, known: np.ndarray, dates: np.ndarray,
                 indices: np.ndarray) -> None:
    cut = np.datetime64(cutoff, "ns")
    require(indices.size > 0, f"{label}: empty training set")
    require((known[indices] < cut).all(), f"{label}: known target not strictly before cut")
    require((dates[indices] < cut).all(), f"{label}: signal date not strictly before cut")
    require(str(receipt.get("last_known", receipt.get("last_label_known", ""))) == str(known[indices].max()),
            f"{label}: receipt last-known mismatch")
    receipt_signal = receipt.get("last_signal")
    if receipt_signal is not None:
        require(str(receipt_signal) == str(dates[indices].max()), f"{label}: receipt last-signal mismatch")
    require("post2025_labels_used" in receipt and receipt["post2025_labels_used"] is False,
            f"{label}: receipt does not explicitly exclude future labels")
    if "post2025_label_fit" in receipt:
        require(receipt["post2025_label_fit"] is False, f"{label}: receipt post-2025 label fit flag is not false")
    require(not np.isnat(known[indices]).any(), f"{label}: NaT known date in training set")


def plan_and_receipt_checks(family: str, receipt_path: Path, receipt: dict[str, Any], plan_path: Path,
                            train_script: Path, source_hashes: dict[str, str]) -> dict[str, str]:
    plan = read_json(plan_path)
    require(receipt.get("plan_sha256") == file_sha256(plan_path), f"{family}: receipt plan hash mismatch")
    require(receipt.get("source_sha256") == file_sha256(train_script), f"{family}: receipt training source hash mismatch")
    for key in ("post2025_labels_fit", "post2025_label_fit"):
        if key in plan:
            require(plan[key] is False, f"{family}: plan has {key} enabled")
    if family == "B89":
        require(plan.get("post2025_label_fit") is False and plan.get("early_stopping") is False,
                "B89: plan does not rule out post-2025 labels/early stopping")
    if family in ("B91", "B92", "B98"):
        require(plan.get("post2025_labels_fit") is False, f"{family}: plan does not rule out post-2025 labels")
    if family == "B98":
        require(plan.get("no_early_stopping") is True, "B98: plan does not rule out early stopping")
        require(receipt.get("helper_sha256") == file_sha256(ROOT / "src/quant_research/ranking_loss_v98.py"),
                "B98: receipt helper hash mismatch")
    result = {"plan": file_sha256(plan_path), "training_script": file_sha256(train_script)}
    plan_inputs = plan.get("inputs", {})
    require(isinstance(plan_inputs, dict) and plan_inputs, f"{family}: plan input hash map missing")
    migrations = source_migrations(ROOT)
    for relative, expected_hash in plan_inputs.items():
        resolved_relative = migrations.get((relative, expected_hash), relative)
        source_path = ROOT / resolved_relative
        require(source_path.is_file(), f"{family}: planned source is missing: {relative}")
        actual_hash = file_sha256(source_path)
        require(actual_hash == expected_hash, f"{family}: planned source hash mismatch: {relative}")
        result[f"input:{relative}"] = actual_hash
        if resolved_relative != relative:
            result[f"input_migration:{relative}"] = resolved_relative
    if family == "B98":
        result["ranking_helper"] = file_sha256(ROOT / "src/quant_research/ranking_loss_v98.py")
    return result


def output_split(family: str, year: int | None, all_rows: int, future_rows: int, dates: np.ndarray) -> tuple[str, int, int]:
    if family == "B89":
        return "future", 0, future_rows
    if year == 2025:
        return "future", 0, future_rows
    require(year is not None, f"{family}: missing cut year")
    first = int(np.searchsorted(dates, np.datetime64(f"{year}-01-01", "ns"), side="left"))
    return "research_tail", first, all_rows


def record_hashes(folder: Path, receipt: dict[str, Any], indices: np.ndarray | None,
                  weights: np.ndarray | None, *, pair_weights_path: Path | None = None) -> dict[str, Any]:
    def saved_hash(name: str) -> str | None:
        path = folder / name
        return file_sha256(path) if path.is_file() else None

    index_path = folder / "training_indices.npy"
    weight_path = pair_weights_path or (folder / "sample_weights.npy")
    hashes = {
        "plan_sha256": receipt.get("plan_sha256"),
        "model_sha256": saved_hash("model.joblib"),
        "prediction_sha256": saved_hash("prediction.npy"),
        "indices_sha256": file_sha256(index_path) if index_path.is_file() else (array_sha256(indices) if indices is not None else None),
        "weights_sha256": file_sha256(weight_path) if weight_path.is_file() else (array_sha256(weights) if weights is not None else None),
    }
    pairs_path = folder / "pairs.npy"
    hashes["pairs_sha256"] = file_sha256(pairs_path) if pairs_path.is_file() else None
    return hashes


def verify_receipt_files(folder: Path, receipt: dict[str, Any]) -> None:
    expected = receipt.get("files")
    require(isinstance(expected, dict) and expected, f"{folder}: receipt has no file hashes")
    for name, digest in expected.items():
        path = folder / name
        require(path.is_file(), f"{folder}: receipt file missing: {name}")
        require(file_sha256(path) == digest, f"{folder}: hash mismatch for {name}")
    for necessary in ("model.joblib", "prediction.npy"):
        require(necessary in expected, f"{folder}: receipt does not hash {necessary}")


def discover(folder: Path) -> list[Path]:
    return sorted(folder.glob("*/receipt.json"))


def make_cat_task(family: str, receipt_path: Path, inputs: dict[str, Any], source_hashes: dict[str, str]) -> dict[str, Any]:
    folder = receipt_path.parent
    receipt = read_json(receipt_path)
    verify_receipt_files(folder, receipt)
    label = str(receipt.get("label", receipt.get("task", {}).get("label", "")))
    require(label in TARGETS, f"{folder}: unknown target label {label}")
    cutoff_year = 2025 if family == "B89" else int(receipt.get("cut", receipt.get("task", {}).get("cut", -1)))
    require(cutoff_year in range(2020, 2026), f"{folder}: invalid cutoff {cutoff_year}")
    cutoff = "2025-01-01" if family == "B89" else f"{cutoff_year}-01-01"
    y = inputs["labels"][label]
    target_column = int(receipt.get("target_column", 1)) if family == "B89" else 1
    require(target_column < y.shape[1], f"{folder}: invalid target column")
    eligible = train_rows(inputs["dates"], inputs["known"], y[:, 0], cutoff)
    if family == "B91":
        eligible = eligible[inputs["domain"][eligible]]
    ix = eligible
    if family == "B91":
        saved = load_array(folder / "training_indices.npy", mmap=False)
        check_index_order(saved, ix, str(folder))
        ix = saved.astype(np.int64, copy=False)
    if family == "B89":
        require(np.isfinite(y[ix, target_column]).all(), f"{folder}: nonfinite fitted Y")
        require(receipt.get("target") in ("z", "rank"), f"{folder}: unexpected transformed target")
        require(receipt.get("post2025_labels_used") is False and receipt.get("post2025_early_stopping") is False,
                f"{folder}: receipt does not rule out future labels/early stopping")
        require(int(receipt.get("target_column", -1)) == {"z": 2, "rank": 3}[receipt["target"]],
                f"{folder}: target column receipt mismatch")
    else:
        require(receipt.get("target") == "median", f"{folder}: expected median Y")
        require(np.isfinite(y[ix, 1]).all(), f"{folder}: nonfinite fitted median Y")
        require(receipt.get("post2025_labels_used") is False and receipt.get("early_stopping") is False,
                f"{folder}: receipt does not rule out future labels/early stopping")
    if family == "B91":
        require(receipt.get("domain_sha256") == file_sha256(B91 / "research_domain.npy"), f"{folder}: domain hash mismatch")
    check_cutoff(receipt, str(folder), cutoff, inputs["known"], inputs["dates"], ix)
    require(int(receipt.get("train_rows", -1)) == len(ix), f"{folder}: receipt train row count mismatch")
    require(receipt.get("x") == "rank" and int(receipt.get("input_factors", receipt.get("feature_count", -1))) == 279,
            f"{folder}: feature contract mismatch")
    if family == "B89":
        require(receipt.get("train_start") == "2010-01-01" and receipt.get("cutoff_exclusive") == cutoff,
                f"{folder}: B89 cut receipt mismatch")
    else:
        require(receipt.get("cutoff_exclusive") == cutoff, f"{folder}: cutoff receipt mismatch")
    weights = equal_date_weights(inputs["dates"][ix])
    _, date_inverse, date_counts = np.unique(inputs["dates"][ix], return_inverse=True, return_counts=True)
    date_weight_sums = np.bincount(date_inverse, weights=weights, minlength=len(date_counts))
    expected_per_date = float(len(ix) / len(date_counts))
    require(np.allclose(date_weight_sums, expected_per_date, rtol=1e-12, atol=1e-8),
            f"{folder}: date weights are not equally normalized")
    require(np.isclose(float(weights.sum()), float(len(ix)), rtol=1e-12, atol=1e-8),
            f"{folder}: date weights do not sum to training row count")

    plan_path = B89 / "target_fit_plan.json" if family == "B89" else B91 / "plan.json"
    script_path = ROOT / "scripts/fit_targets_v89.py" if family == "B89" else ROOT / "scripts/train_conditional_domain_v91.py"
    plan_hashes = plan_and_receipt_checks(family, receipt_path, receipt, plan_path, script_path, source_hashes)
    if family == "B89":
        plan = read_json(plan_path)
        require(plan.get("post2025_label_fit") is False and plan.get("early_stopping") is False,
                "B89 plan fails future-label/early-stop proof")
        configured = yaml.safe_load((ROOT / "config/final_evaluation_v88.yaml").read_text())["model_parameters"]
        require(receipt.get("parameters") == configured, f"{folder}: B89 parameters differ from frozen config")
    else:
        require(receipt.get("parameters") == read_json(plan_path).get("model_parameters"),
                f"{folder}: CatBoost parameter receipt differs from preregistered plan")

    split, first, last = output_split(family, cutoff_year, len(inputs["dates"]), len(inputs["future_keys"]), inputs["dates"])
    require(int(receipt.get("first", first)) == first and int(receipt.get("last", last)) == last,
            f"{folder}: forecast span differs from reconstructed keys")
    model_path, prediction_path = folder / "model.joblib", folder / "prediction.npy"
    model = joblib.load(model_path)
    require(isinstance(model, (CatBoostRegressor,)), f"{folder}: expected CatBoostRegressor")
    params = receipt.get("parameters", {})
    fitted_params = model.get_params()
    for key, value in params.items():
        require(fitted_params.get(key) == value, f"{folder}: saved model parameter mismatch for {key}")
    return {
        "family": family, "folder": str(folder), "receipt_path": str(receipt_path), "receipt": receipt,
        "label": label, "cutoff_year": cutoff_year, "cutoff": cutoff, "target_column": target_column,
        "indices": ix, "weights": weights, "split": split, "first": first, "last": last,
        "model_kind": "catboost_regressor", "source_hashes": source_hashes, "plan_hashes": plan_hashes,
        "hashes": record_hashes(folder, receipt, ix, weights),
    }


def ridge_statistics(inputs: dict[str, Any]) -> dict[tuple[str, str, int], np.ndarray]:
    """Rebuild daily-equal Ridge coefficients from source rows, without fit code."""
    selections = read_json(F82 / "selections.json")["pools"]["prune90"]
    manifest = read_json(F82 / "inputs/manifest.json")["factor_columns"]
    require(len(manifest) == 279, "F82 factor manifest must contain 279 columns")
    columns = np.asarray([manifest.index(name) for name in selections], dtype=np.int64)
    require(columns.size == 197 and len(np.unique(columns)) == 197, "Ridge selected-column contract mismatch")
    cuts = np.asarray([f"{year}-01-01" for year in range(2020, 2026)], dtype="datetime64[ns]")
    k = len(columns) + 1
    reconstructed: dict[tuple[str, str, int], np.ndarray] = {}
    for label in TARGETS:
        y = inputs["labels"][label]
        for pool_name in ("full", "domain"):
            grams = np.zeros((6, k, k), dtype=np.float64)
            rhs = np.zeros((6, k), dtype=np.float64)
            day_count = np.zeros(6, dtype=np.int64)
            row_count = np.zeros(6, dtype=np.int64)
            for sl in daily_slices(inputs["dates"]):
                valid = np.isfinite(y[sl, 0]) & ~np.isnat(inputs["known"][sl])
                local = np.flatnonzero(valid)
                if not local.size:
                    continue
                known_values = inputs["known"][sl][local]
                require(np.unique(known_values).size == 1, f"{label}/{pool_name}: mixed known dates within one signal date")
                target_values = y[sl, 1][local].astype(np.float64, copy=False)
                require(np.isfinite(target_values).all(), f"{label}/{pool_name}: nonfinite median Y")
                global_rows = local + sl.start
                if pool_name == "domain":
                    keep = inputs["domain"][global_rows]
                    local, global_rows, target_values = local[keep], global_rows[keep], target_values[keep]
                if not len(global_rows):
                    continue
                bin_index = int(np.searchsorted(cuts, known_values[0], side="right"))
                if bin_index >= len(cuts):
                    continue
                require(inputs["dates"][sl.start] < cuts[bin_index], "Ridge source signal is not before maturity cutoff")
                raw_x = np.asarray(inputs["x"][global_rows][:, columns], dtype=np.float64)
                require(np.isfinite(raw_x).all(), f"{label}/{pool_name}: nonfinite fitted X")
                augmented = np.empty((len(global_rows), k), dtype=np.float64)
                augmented[:, 0] = 1.0
                augmented[:, 1:] = raw_x
                grams[bin_index] += augmented.T @ augmented / len(global_rows)
                rhs[bin_index] += augmented.T @ target_values / len(global_rows)
                day_count[bin_index] += 1
                row_count[bin_index] += len(global_rows)
            penalty = np.diag(np.r_[0.0, np.full(len(columns), 0.01)])
            cumulative_g = np.cumsum(grams, axis=0)
            cumulative_b = np.cumsum(rhs, axis=0)
            cumulative_days = np.cumsum(day_count)
            for i, year in enumerate(range(2020, 2026)):
                require(cumulative_days[i] > 0, f"{label}/{pool_name}/{year}: no mature days")
                coef = np.linalg.solve(cumulative_g[i] / cumulative_days[i] + penalty,
                                       cumulative_b[i] / cumulative_days[i])
                reconstructed[(label, pool_name, year)] = coef
    return reconstructed


def make_ridge_task(receipt_path: Path, inputs: dict[str, Any], source_hashes: dict[str, str],
                    reconstructed: dict[tuple[str, str, int], np.ndarray]) -> dict[str, Any]:
    folder = receipt_path.parent
    receipt = read_json(receipt_path)
    verify_receipt_files(folder, receipt)
    label = str(receipt["label"])
    year = int(receipt["cut"])
    pool = str(receipt["pool"])
    require(label in TARGETS and year in range(2020, 2026) and pool in ("full", "domain"), f"{folder}: invalid Ridge key")
    y = inputs["labels"][label]
    cutoff = f"{year}-01-01"
    expected = train_rows(inputs["dates"], inputs["known"], y[:, 0], cutoff)
    if pool == "domain":
        expected = expected[inputs["domain"][expected]]
    check_cutoff(receipt, str(folder), cutoff, inputs["known"], inputs["dates"], expected)
    require(int(receipt.get("train_rows", -1)) == len(expected), f"{folder}: Ridge row count mismatch")
    require(receipt.get("x") == "rank" and receipt.get("target") == "median", f"{folder}: Ridge X/Y contract mismatch")
    require(float(receipt.get("ridge_lambda", -1)) == 0.01 and receipt.get("intercept_penalized") is False,
            f"{folder}: Ridge penalty contract mismatch")
    weights = equal_date_weights(inputs["dates"][expected])
    model_data = joblib.load(folder / "model.joblib")
    model_keys = set(model_data) if isinstance(model_data, dict) else set()
    require({"coefficients", "columns"} <= model_keys <= {"coefficients", "columns", "iterations"},
            f"{folder}: invalid Ridge model dictionary keys {sorted(model_keys)}")
    if "iterations" in model_data:
        iterations = model_data["iterations"]
        require(isinstance(iterations, (int, np.integer)) and not isinstance(iterations, (bool, np.bool_))
                and int(iterations) >= 0, f"{folder}: invalid legacy iterations value")
    columns_saved = np.asarray(model_data["columns"])
    coef = np.asarray(model_data["coefficients"], dtype=np.float64)
    selections = read_json(F82 / "selections.json")["pools"]["prune90"]
    manifest = read_json(F82 / "inputs/manifest.json")["factor_columns"]
    expected_columns = np.asarray([manifest.index(name) for name in selections], dtype=np.int64)
    require(np.array_equal(columns_saved, expected_columns), f"{folder}: Ridge source-column order mismatch")
    require(coef.shape == (198,) and np.isfinite(coef).all(), f"{folder}: Ridge coefficient shape/finiteness mismatch")
    rebuilt_coef = reconstructed[(label, pool, year)]
    coef_error = float(np.max(np.abs(coef - rebuilt_coef)))
    require(coef_error < 1e-8, f"{folder}: Ridge coefficients differ from rebuilt daily-equal fit ({coef_error})")

    source_folder = F82 / f"fits/{label}__{year}__prune90__ridge__rank__median__pool"
    copied_reference = pool == "full" and year < 2025
    require(receipt.get("copied_reference") is copied_reference, f"{folder}: copied-reference receipt flag mismatch")
    identical_reference = None
    if copied_reference:
        recorded_error = receipt.get("independent_coefficient_error")
        require(recorded_error is not None and float(recorded_error) < 1e-10,
                f"{folder}: original coefficient comparison receipt failed")
        for filename in ("model.joblib", "prediction.npy"):
            src, dst = source_folder / filename, folder / filename
            require(src.is_file() and dst.is_file(), f"{folder}: copied reference file missing {filename}")
            require(streams_equal(src, dst), f"{folder}: full reference is not byte-identical to F82 {filename}")
        identical_reference = True
    split, first, last = output_split("B92", year, len(inputs["dates"]), len(inputs["future_keys"]), inputs["dates"])
    require(int(receipt.get("first", first)) == first and int(receipt.get("last", last)) == last,
            f"{folder}: Ridge prediction span mismatch")
    plan_hashes = plan_and_receipt_checks("B92", receipt_path, receipt, B92 / "plan.json",
                                          ROOT / "scripts/train_conditional_ridge_v92.py", source_hashes)
    require(receipt.get("columns") == expected_columns.tolist(), f"{folder}: Ridge receipt columns mismatch")
    hashes = record_hashes(folder, receipt, expected, weights)
    hashes["ridge_source_model_sha256"] = file_sha256(source_folder / "model.joblib") if copied_reference else None
    hashes["ridge_source_prediction_sha256"] = file_sha256(source_folder / "prediction.npy") if copied_reference else None
    return {
        "family": "B92", "folder": str(folder), "receipt_path": str(receipt_path), "receipt": receipt,
        "label": label, "cutoff_year": year, "cutoff": cutoff, "pool": pool, "indices": expected,
        "weights": weights, "split": split, "first": first, "last": last, "model_kind": "ridge197",
        "source_hashes": source_hashes, "plan_hashes": plan_hashes, "hashes": hashes,
        "ridge_coefficient_max_abs_error": coef_error, "copied_reference": copied_reference,
        "reference_byte_identical": identical_reference,
    }


def streams_equal(left: Path, right: Path) -> bool:
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            ba, bb = a.read(8 * 1024 * 1024), b.read(8 * 1024 * 1024)
            if ba != bb:
                return False
            if not ba:
                return True


def make_ranker_task(receipt_path: Path, inputs: dict[str, Any], source_hashes: dict[str, str]) -> dict[str, Any]:
    folder = receipt_path.parent
    receipt = read_json(receipt_path)
    verify_receipt_files(folder, receipt)
    task = receipt.get("task", {})
    label, year, method = str(task.get("label", "")), int(task.get("cut", -1)), str(task.get("method", ""))
    require(label in TARGETS and year in range(2020, 2026) and method in ("uniform", "top_profit"),
            f"{folder}: invalid ranker identity")
    cutoff = f"{year}-01-01"
    y = inputs["labels"][label]
    expected = train_rows(inputs["dates"], inputs["known"], y[:, 0], cutoff)
    expected = expected[inputs["domain"][expected]]
    indices = load_array(folder / "training_indices.npy", mmap=False)
    check_index_order(indices, expected, str(folder))
    indices = indices.astype(np.int64, copy=False)
    check_cutoff(receipt, str(folder), cutoff, inputs["known"], inputs["dates"], indices)
    require(int(receipt.get("train_rows", -1)) == len(indices), f"{folder}: ranker row count mismatch")
    require(receipt.get("x") == "rank" and receipt.get("input_factors") == 279, f"{folder}: ranker feature contract mismatch")
    require(receipt.get("target") == "within-date ordered five-day returns", f"{folder}: ranker target mismatch")
    require(receipt.get("post2025_labels_used") is False, f"{folder}: ranker receipt future-label flag mismatch")
    plan_hashes = plan_and_receipt_checks("B98", receipt_path, receipt, B98 / "plan.json",
                                          ROOT / "scripts/train_ranking_loss_v98.py", source_hashes)
    plan = read_json(B98 / "plan.json")
    require(receipt.get("parameters") == plan.get("parameters"), f"{folder}: ranker parameters differ from plan")
    model = joblib.load(folder / "model.joblib")
    require(isinstance(model, CatBoostRanker), f"{folder}: expected CatBoostRanker")
    fitted = model.get_params()
    for key, value in receipt["parameters"].items():
        require(fitted.get(key) == value, f"{folder}: ranker saved parameter mismatch for {key}")
    effective = model.get_all_params()
    for key, value in receipt.get("effective_parameters", {}).items():
        require(effective.get(key) == value, f"{folder}: effective ranker parameter mismatch for {key}")
    pair_report = audit_rank_pairs(folder, inputs["dates"][indices], y[indices, 0], method)
    pairs_path, weights_path = folder / "pairs.npy", folder / "pair_weights.npy"
    pairs = load_array(pairs_path, mmap=False)
    pair_weights = load_array(weights_path, mmap=False)
    split, first, last = output_split("B98", year, len(inputs["dates"]), len(inputs["future_keys"]), inputs["dates"])
    require(int(receipt.get("first", first)) == first and int(receipt.get("last", last)) == last,
            f"{folder}: ranker forecast span mismatch")
    return {
        "family": "B98", "folder": str(folder), "receipt_path": str(receipt_path), "receipt": receipt,
        "label": label, "cutoff_year": year, "cutoff": cutoff, "method": method, "indices": indices,
        "weights": pair_weights, "pairs": pairs, "split": split, "first": first, "last": last,
        "model_kind": "catboost_ranker", "source_hashes": source_hashes, "plan_hashes": plan_hashes,
        "hashes": record_hashes(folder, receipt, indices, pair_weights, pair_weights_path=weights_path),
        "pair_audit": pair_report,
    }


def audit_rank_pairs(folder: Path, dates: np.ndarray, y: np.ndarray, method: str) -> dict[str, Any]:
    pairs = load_array(folder / "pairs.npy", mmap=False)
    weights = load_array(folder / "pair_weights.npy", mmap=False).astype(np.float64, copy=False)
    require(pairs.ndim == 2 and pairs.shape[1] == 2 and np.issubdtype(pairs.dtype, np.integer),
            f"{folder}: malformed pair indices")
    require(len(pairs) > 0 and len(pairs) == len(weights), f"{folder}: pair/weight count mismatch")
    require(pairs.min() >= 0 and pairs.max() < len(y), f"{folder}: pair index out of training range")
    require(np.isfinite(y).all() and np.isfinite(weights).all() and (weights > 0).all(), f"{folder}: nonfinite pair input/weight")
    win, lose = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    require(np.all(dates[win] == dates[lose]), f"{folder}: pair spans signal dates")
    require(np.all(y[win] > y[lose]), f"{folder}: pair winner is not strictly above loser")
    key = win * len(y) + lose
    require(len(np.unique(key)) == len(key), f"{folder}: duplicate pair")
    day_groups: dict[np.datetime64, np.ndarray] = {}
    for sl in daily_slices(dates):
        day_groups[dates[sl.start]] = np.arange(sl.start, sl.stop, dtype=np.int64)
    pair_day = dates[win]
    order = np.argsort(pair_day, kind="stable")
    ordered_days = pair_day[order]
    pair_boundaries = np.flatnonzero(ordered_days[1:] != ordered_days[:-1]) + 1
    pair_starts = np.r_[0, pair_boundaries]
    pair_stops = np.r_[pair_boundaries, len(order)]
    pairs_by_day: dict[np.datetime64, np.ndarray] = {}
    for start, stop in zip(pair_starts, pair_stops):
        day = ordered_days[start]
        pairs_by_day[day] = order[start:stop]
    day_pair_count: dict[np.datetime64, int] = {}
    weight_errors: list[float] = []
    total_errors: list[float] = []
    for day, rows in day_groups.items():
        pidx = pairs_by_day.get(day, np.empty(0, dtype=np.int64))
        z = y[rows]
        _, counts = np.unique(z, return_counts=True)
        possible = int((len(z) * len(z) - np.sum(counts * counts)) // 2)
        wanted = min(1000, possible)
        require(len(pidx) == wanted, f"{folder}: {day} pair count {len(pidx)} != {wanted}")
        day_pair_count[day] = len(pidx)
        if not len(pidx):
            continue
        total_error = abs(float(weights[pidx].sum()) - 1000.0)
        total_errors.append(total_error)
        require(total_error < 1e-7, f"{folder}: {day} query pair weights do not sum to 1000")
        if method == "uniform":
            raw = np.ones(len(pidx), dtype=np.float64)
        else:
            local_rank = (rankdata(z, method="average") - 1) / max(1, len(z) - 1)
            local_win = win[pidx] - rows[0]
            local_lose = lose[pidx] - rows[0]
            raw = np.clip(y[win[pidx]] - y[lose[pidx]], 1e-4, 0.2)
            raw *= 1.0 + 4.0 * (local_rank[local_win] > 0.9)
        expected = raw * (1000.0 / raw.sum())
        error = float(np.max(np.abs(weights[pidx] - expected)))
        weight_errors.append(error)
        require(error < 1e-8, f"{folder}: {day} pair weights differ from {method} formula")
    dates_file = folder / "pair_dates.parquet"
    table = pd.read_parquet(dates_file)
    required_cols = {"date", "rows", "pairs", "weight"}
    require(required_cols <= set(table.columns), f"{folder}: pair_dates table columns missing")
    require(len(table) == len(day_groups), f"{folder}: pair_dates group count mismatch")
    table_dates = pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d").tolist()
    source_dates = [str(pd.Timestamp(day).date()) for day in day_groups]
    require(table_dates == source_dates, f"{folder}: pair_dates sequence mismatch")
    for row, day in zip(table.itertuples(index=False), day_groups):
        rows = day_groups[day]
        require(int(row.rows) == len(rows) and int(row.pairs) == day_pair_count[day], f"{folder}: pair_dates counts mismatch")
        actual_weight = float(weights[pairs_by_day.get(day, np.empty(0, dtype=np.int64))].sum())
        require(abs(float(row.weight) - actual_weight) < 1e-7, f"{folder}: pair_dates weight mismatch")
    # The project's audit helper is a secondary check; the independent checks above stand alone.
    from quant_research.ranking_loss_v98 import audit_pairs as helper_audit
    helper = helper_audit(dates, y, pairs, weights, method=method, max_pairs=1000)
    return {
        "pairs": int(len(pairs)), "days": int(len(day_groups)), "active_days": int(sum(v > 0 for v in day_pair_count.values())),
        "max_day_weight_error": max(total_errors, default=0.0), "max_formula_weight_error": max(weight_errors, default=0.0),
        "same_day": True, "strict_winner_order": True, "pair_dates_consistent": True, "helper_secondary": helper,
    }


def validate_catalog(expected_paths: list[Path], family: str, receipts: list[Path]) -> None:
    actual = {p.parent.resolve() for p in receipts}
    expected = {p.resolve() for p in expected_paths}
    missing, extra = expected - actual, actual - expected
    require(not missing, f"{family}: completed fit receipts missing for: {sorted(str(x) for x in missing)}")
    if family != "B98":
        require(not extra, f"{family}: unexpected fit receipts: {sorted(str(x) for x in extra)}")


def catalogs() -> dict[str, list[Path]]:
    b89 = discover(B89 / "fits")
    expected_b89 = [B89 / f"fits/{label}__{target}" for label in TARGETS for target in ("z", "rank")]
    validate_catalog(expected_b89, "B89", b89)
    b91 = discover(B91 / "fits")
    expected_b91 = [B91 / f"fits/{label}__{year}" for label in TARGETS for year in range(2020, 2026)]
    validate_catalog(expected_b91, "B91", b91)
    b92 = discover(B92 / "fits")
    expected_b92 = [B92 / f"fits/{label}__{year}__{pool}" for label in TARGETS for year in range(2020, 2026) for pool in ("full", "domain")]
    validate_catalog(expected_b92, "B92", b92)
    b98 = discover(B98 / "fits")
    initial_plan = read_json(B98 / "plan.json").get("initial_tasks", [])
    require(len(initial_plan) == 8, "B98: plan does not define all eight initial fits")
    expected_b98 = {B98 / "fits" / f"{task['label']}__{task['cut']}__{task['method']}" for task in initial_plan}
    actual_b98 = {p.parent for p in b98}
    require(expected_b98 <= actual_b98, f"B98: one or more of eight initial fits lacks a completed receipt")
    for receipt_path in b98:
        receipt = read_json(receipt_path)
        task = receipt.get("task", {})
        require(receipt_path.parent.name == f"{task.get('label')}__{task.get('cut')}__{task.get('method')}",
                f"B98: fit directory/task mismatch {receipt_path.parent}")
        if int(task.get("cut", -1)) not in (2020, 2025):
            require(int(task["cut"]) in (2021, 2022, 2023, 2024), f"B98: invalid confirmation cut at {receipt_path}")
    return {"B89": b89, "B91": b91, "B92": b92, "B98": b98}


def audit_prediction(task: dict[str, Any]) -> dict[str, Any]:
    folder = Path(task["folder"])
    model = joblib.load(folder / "model.joblib")
    prediction = load_array(folder / "prediction.npy")
    require(prediction.ndim == 1 and prediction.dtype in (np.dtype("float32"), np.dtype("float64")),
            f"{folder}: saved prediction must be a float32/float64 vector")
    require(np.isfinite(prediction).all(), f"{folder}: saved prediction has nonfinite values")
    source = S88 / "inputs/rank.npy" if task["split"] == "future" else F82 / "inputs/rank.npy"
    matrix = load_array(source)
    lo, hi = int(task["first"]), int(task["last"])
    require(0 <= lo <= hi <= len(matrix) and len(prediction) == hi - lo,
            f"{folder}: prediction length does not match aligned key span")
    max_abs, max_rel, sum_sq, count = 0.0, 0.0, 0.0, 0
    exact_count = 0
    for start in range(lo, hi, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, hi)
        chunk = matrix[start:stop]
        if task["model_kind"] == "ridge197":
            columns = np.asarray(model["columns"], dtype=np.int64)
            coef = np.asarray(model["coefficients"], dtype=np.float64)
            fresh = np.asarray(chunk[:, columns], dtype=np.float64) @ coef[1:] + coef[0]
        else:
            chunk = np.asarray(chunk, dtype=np.float32)
            fresh = model.predict(chunk, thread_count=4)
        fresh = np.asarray(fresh).reshape(-1)
        saved = np.asarray(prediction[start - lo:stop - lo])
        require(fresh.shape == saved.shape, f"{folder}: model predict shape mismatch")
        require(np.isfinite(fresh).all(), f"{folder}: recomputed prediction is nonfinite")
        aligned = fresh.astype(saved.dtype, copy=False)
        delta = np.abs(saved.astype(np.float64) - aligned.astype(np.float64))
        max_abs = max(max_abs, float(delta.max(initial=0.0)))
        denominator = np.maximum(np.abs(saved.astype(np.float64)), 1e-12)
        max_rel = max(max_rel, float((delta / denominator).max(initial=0.0)))
        sum_sq += float(np.dot(delta, delta))
        count += len(delta)
        exact_count += int(np.count_nonzero(delta == 0))
    rmse = float(np.sqrt(sum_sq / max(count, 1)))
    if prediction.dtype == np.float32:
        require(max_abs == 0.0, f"{folder}: float32 prediction is not exact after saved-dtype alignment (max_abs={max_abs})")
    else:
        require(max_abs <= 1e-10, f"{folder}: float64 prediction differs (max_abs={max_abs})")
    return {"prediction_rows": count, "max_abs_error": max_abs, "max_relative_error": max_rel,
            "rmse": rmse, "exact_values": exact_count, "exact_fraction": exact_count / max(count, 1),
            "recomputed_dtype": str(np.dtype("float64") if task["model_kind"] == "ridge197" else np.dtype("float64"))}


def task_record(task: dict[str, Any]) -> dict[str, Any]:
    result = {k: v for k, v in task.items() if k not in {"receipt", "indices", "weights", "pairs"}}
    result["hashes"] = task["hashes"]
    result["plan_hashes"] = task["plan_hashes"]
    return result


def audit_main(workers: int = WORKERS) -> dict[str, Any]:
    require(workers == 4, "This audit is configured for exactly four prediction workers")
    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT / "audit_report.json"
    report: dict[str, Any] = {
        "status": "RUNNING", "audit_script_sha256": file_sha256(Path(__file__).resolve()),
        "output_directory": str(OUT), "records": [], "failures": [],
    }
    atomic_json(report_path, report)
    try:
        source_hashes = checked_source_hashes()
        report["source_hashes"] = source_hashes
        paths = catalogs()
        inputs = load_inputs()
        tasks: list[dict[str, Any]] = []
        for receipt_path in paths["B89"]:
            tasks.append(make_cat_task("B89", receipt_path, inputs, source_hashes))
        for receipt_path in paths["B91"]:
            tasks.append(make_cat_task("B91", receipt_path, inputs, source_hashes))
        ridge_rebuilt = ridge_statistics(inputs)
        for receipt_path in paths["B92"]:
            tasks.append(make_ridge_task(receipt_path, inputs, source_hashes, ridge_rebuilt))
        for receipt_path in paths["B98"]:
            tasks.append(make_ranker_task(receipt_path, inputs, source_hashes))
        # Pair samples must be identical across the two fixed weighting variants.
        by_rank_group: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for task in tasks:
            if task["family"] == "B98":
                by_rank_group.setdefault((task["label"], task["cutoff_year"]), {})[task["method"]] = task["pairs"]
        for key, variants in by_rank_group.items():
            if "uniform" in variants and "top_profit" in variants:
                require(np.array_equal(variants["uniform"], variants["top_profit"]),
                        f"B98 {key}: pair draws differ by weighting method")
        require(sum(bool(task.get("copied_reference")) for task in tasks) == 10,
                "B92: expected exactly ten full-market forecasts copied from F82")
        report["models_planned"] = len(tasks)
        report["records"] = [task_record(task) for task in tasks]
        atomic_json(report_path, report)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(audit_prediction, {key: task[key] for key in
                    ("folder", "split", "first", "last", "model_kind")}): task
                for task in tasks
            }
            for future in concurrent.futures.as_completed(future_map):
                task = future_map[future]
                try:
                    result = future.result()
                    task["prediction_audit"] = result
                    for record in report["records"]:
                        if record["folder"] == task["folder"]:
                            record["prediction_audit"] = result
                            record["status"] = "PASS"
                            break
                except Exception as exc:
                    failure = {"folder": task["folder"], "error": repr(exc), "traceback": traceback.format_exc()}
                    report["failures"].append(failure)
                    for record in report["records"]:
                        if record["folder"] == task["folder"]:
                            record["status"] = "FAIL"
                            record["error"] = repr(exc)
                            break
                atomic_json(report_path, report)
        verify_hashed_file_stats_unchanged()
        report["status"] = "FAIL" if report["failures"] else "PASS"
        report["models_audited"] = len(tasks)
        atomic_json(report_path, report)
        if report["failures"]:
            raise RuntimeError(f"Model audit failed for {len(report['failures'])} model(s); report retained at {report_path}")
        atomic_json(OUT / "acceptance.json", {
            "status": "PASS",
            "models": len(tasks),
            "models_audited": len(tasks),
            "report": str(report_path),
            "audit_script_sha256": file_sha256(Path(__file__).resolve()),
        })
        return report
    except Exception as exc:
        report["status"] = "FAIL"
        report.setdefault("failures", []).append({"error": repr(exc), "traceback": traceback.format_exc()})
        try:
            verify_hashed_file_stats_unchanged()
        except Exception as stat_exc:
            report["failures"].append({"error": repr(stat_exc), "traceback": traceback.format_exc()})
        atomic_json(report_path, report)
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    result = audit_main(workers=args.workers)
    print(json.dumps({"status": result["status"], "models_audited": result["models_audited"],
                      "report": str(OUT / "audit_report.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
