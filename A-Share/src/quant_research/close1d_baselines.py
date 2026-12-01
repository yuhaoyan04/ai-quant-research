"""Fit and evaluate the fixed close1d research baselines on the five expanding splits."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from threadpoolctl import threadpool_limits
import yaml

from quant_research.close1d_preprocessing import CONFIG, KEYS, write_partition
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.robustness import circular_block_bootstrap_mean


OUTPUT = ROOT / "data/processed/a_share_close1d_baselines_v1"
COMPOSITES = ("equal_weight", "ic_weight")
FITTED = ("ols", "ridge", "rf", "xgboost")


@dataclass(frozen=True)
class Study:
    x: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    known: np.ndarray
    keys: pa.Table
    masks: dict[str, np.ndarray]


def daily_slices(dates: np.ndarray):
    changes = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
    return (slice(left, right) for left, right in zip(changes[:-1], changes[1:], strict=True))


def spearman_columns(x: np.ndarray, y: np.ndarray, minimum: int) -> np.ndarray:
    """Spearman IC per column on the shared, already-eligible stocks."""
    if len(y) < minimum:
        return np.full(x.shape[1], np.nan)
    xr = rankdata(x, axis=0, method="average")
    yr = rankdata(y, method="average")
    midpoint = (len(y) + 1) / 2
    xr -= midpoint
    yr -= midpoint
    numerator = np.einsum("ij,i->j", xr, yr)
    denominator = np.sqrt(np.einsum("ij,ij->j", xr, xr) * (yr @ yr))
    return np.divide(numerator, denominator, out=np.full(x.shape[1], np.nan), where=denominator > 0)


def ic_weights(ic_by_day: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(ic_by_day)
    n = valid.sum(axis=0)
    mean = np.divide(np.nansum(ic_by_day, axis=0), n,
                     out=np.zeros(ic_by_day.shape[1]), where=n > 0)
    scale = np.abs(mean).sum()
    return (mean / scale if scale > 0 else mean.copy()), mean, n


def load_study(root: Path, manifest: dict, transform: str) -> Study:
    factors = manifest["factor_columns"]
    x = np.empty((manifest["rows"], len(factors)), order="C")
    keys, targets = [], []
    cursor = 0
    for year, info in sorted(manifest["partitions"].items()):
        tables = {}
        for kind in (transform, "targets"):
            info_file = info["files"][kind]
            file = root / info_file["path"]
            checked_hash(file, info_file["sha256"])
            tables[kind] = pq.ParquetFile(file).read()
        features, y = tables[transform], tables["targets"]
        if (len(features) != info["rows"] or not features.select(KEYS).equals(y.select(KEYS))
                or not all(d.year == int(year) for d in set(y["trade_date"].to_pylist()))):
            raise ValueError(f"Misaligned research partition {transform}/{year}")
        for i, factor in enumerate(factors):
            x[cursor:cursor + len(features), i] = features[factor].to_numpy()
        cursor += len(features)
        keys.append(features.select([*KEYS, "instrument_id", "available_date"]))
        targets.append(y)
    all_keys = pa.concat_tables(keys)
    dates = all_keys["trade_date"].to_numpy()
    y = np.concatenate([t["close1d"].to_numpy() for t in targets])
    known = np.concatenate([t["label1d_known_date"].to_numpy() for t in targets])
    valid = np.isfinite(y)
    if cursor != len(x) or not np.isfinite(x).all() or (dates[1:] < dates[:-1]).any():
        raise ValueError("Unexpected research size, ordering or feature finiteness")
    if (not np.array_equal(valid, np.concatenate([t["score_eligible"].to_numpy() for t in targets]))
            or np.any(valid & ~(known < np.datetime64(manifest["holdout_start_inclusive"])))):
        raise ValueError("Unexpected research label eligibility")
    masks = {}
    for fold, split in manifest["folds"].items():
        cutoff = np.datetime64(split["train"]["end_exclusive"])
        mask = valid & (dates < cutoff) & (known < cutoff)
        column = split["train"]["mask"]
        saved = np.concatenate([t[column].to_numpy() if column in t.column_names else np.zeros(len(t), dtype=bool)
                                for t in targets])
        if not np.array_equal(mask, saved) or mask.sum() != split["train"]["eligible_rows"]:
            raise ValueError(f"Invalid maturity mask for fold {fold}")
        masks[fold] = mask
    return Study(x, y, dates, known, all_keys, masks)


def score_output(root: Path, relative: Path, scores: dict[str, np.ndarray], study: Study,
                 first: int, expected_test: dict, minimum: int) -> dict:
    dates = study.dates[first:]
    score_matrix = np.column_stack(list(scores.values()))
    if not np.isfinite(score_matrix).all():
        raise ValueError(f"Nonfinite predictions in {relative}")
    y = study.y[first:]
    colnames = list(scores)
    ranks = np.empty_like(score_matrix)
    stats = []
    for day in daily_slices(dates):
        eligible = np.isfinite(y[day])
        rows = int(eligible.sum())
        ranks[day] = rankdata(-score_matrix[day], axis=0, method="average")
        results = spearman_columns(score_matrix[day][eligible], y[day][eligible], minimum)
        stats.append({"date": dates[day.start].item(), "scorable_stocks": rows, "market_stocks": day.stop-day.start,
                      **dict(zip(colnames, results, strict=True))})
    if len(dates) != expected_test["rows"] or sum(d["scorable_stocks"] for d in stats) != expected_test["eligible_rows"]:
        raise ValueError(f"Test sample mismatch in {relative}")
    out = study.keys.slice(first)
    for i, name in enumerate(scores):
        out = out.append_column(f"{name}_score", pa.array(score_matrix[:, i]))
        out = out.append_column(f"{name}_rank", pa.array(ranks[:, i].copy()))
    daily = pa.Table.from_pandas(pd.DataFrame(stats), preserve_index=False)
    return {"scores": write_partition(root, str(relative / "scores.parquet"), out),
            "daily_ic": write_partition(root, str(relative / "daily_ic.parquet"), daily),
            "test_rows": len(out), "scorable_rows": expected_test["eligible_rows"]}


def composites(output: Path, manifest: dict, transform: str, study: Study, minimum: int) -> dict:
    days = list(daily_slices(study.dates))
    # The label maturity is a market-session date shared by all securities on the signal day.
    for day in days:
        if not (study.known[day] == study.known[day.start]).all():
            raise ValueError("Inconsistent daily label maturity")
    matured_on = study.known[[d.start for d in days]]
    valid = np.isfinite(study.y)
    largest_train = study.masks[max(study.masks)]
    ic_by_day = np.vstack([
        spearman_columns(study.x[day][largest_train[day]], study.y[day][largest_train[day]], minimum) for day in days
    ])
    means = study.x.mean(axis=1)
    receipts = {}
    for fold, split in manifest["folds"].items():
        cutoff = np.datetime64(split["train"]["end_exclusive"])
        train_days = matured_on < cutoff
        if sum(np.count_nonzero(valid[day]) for day, eligible in zip(days, train_days, strict=True) if eligible) != int(
            study.masks[fold].sum()
        ):
            raise ValueError(f"IC training rows do not match fold {fold}")
        weights, mean_ic, n = ic_weights(ic_by_day[train_days])
        first = int(np.searchsorted(study.dates, cutoff))
        relative = Path("composites") / transform / f"fold={fold}"
        scores = {"equal_weight": means[first:], "ic_weight": study.x[first:] @ weights}
        receipt = score_output(output, relative, scores, study, first, split["test"], minimum)
        table = pa.table({"factor": manifest["factor_columns"], "mean_train_ic": mean_ic, "training_ic_days": n,
                          "equal_weight": np.full(len(weights), 1 / len(weights)), "ic_weight": weights})
        receipt["weights"] = write_partition(output, str(relative / "weights.parquet"), table)
        receipt["training_rows"] = int(study.masks[fold].sum())
        receipts[fold] = receipt
        print(f"{transform} {fold}: both composites evaluated", flush=True)
    return receipts


def native_penalized(x: np.ndarray, y: np.ndarray, weights: np.ndarray, test: np.ndarray,
                     methods: tuple[str, ...], ridge: float) -> dict[str, np.ndarray]:
    """Solve the native-unit penalized objectives in a well-conditioned coordinate system."""
    total = weights.sum()
    mean = weights @ x / total
    y_mean = weights @ y / total
    basis = x - mean
    basis *= np.sqrt(weights[:, None] / total)
    scale = np.linalg.norm(basis, axis=0)
    scale[scale == 0] = 1
    basis /= scale
    gram = basis.T @ basis
    cross = basis.T @ ((y - y_mean) * np.sqrt(weights / total))
    inverse = 1 / scale
    results = {}
    for method in methods:
        if method == "ridge":
            coefficients = np.linalg.solve(gram + np.diag(ridge * inverse**2), cross)
        else:
            l1 = .00002 * inverse
            l2 = .00002 * inverse**2 if method == "elasticnet" else np.zeros_like(inverse)
            hessian = gram + np.diag(l2)
            coefficients = np.zeros(len(scale))
            residual = cross.copy()
            for _ in range(40_000):
                for i, diagonal in enumerate(hessian.diagonal()):
                    if diagonal <= 0:
                        continue
                    current = coefficients[i]
                    partial = residual[i] + diagonal * current
                    updated = np.sign(partial) * max(abs(partial) - l1[i], 0) / diagonal
                    coefficients[i] = updated
                    residual -= hessian[:, i] * (updated - current)
                error = np.where(coefficients != 0, np.abs(residual - l1 * np.sign(coefficients)),
                                 np.maximum(np.abs(residual) - l1, 0))
                if error.max() <= 1e-9:
                    break
            else:
                raise ValueError(f"Native {method} stationarity tolerance not met")
        native = coefficients * inverse
        results[method] = test @ native + (y_mean - mean @ native)
    return results


def training_targets(y: np.ndarray, dates: np.ndarray, mode: str) -> np.ndarray:
    """Transform matured training targets within each historical signal day."""
    if mode == "raw":
        return y
    result = y.copy()
    for day in daily_slices(dates):
        actual = y[day]
        if mode == "demeaned":
            result[day] -= np.median(actual)
        elif mode == "rank":
            result[day] = (2 * (rankdata(actual, method="average") - 1) / (len(actual) - 1) - 1
                           if len(actual) > 1 else 0)
        else:
            raise ValueError(f"Unknown training target transform {mode}")
    return result


def fitted(output: Path, manifest: dict, cfg: dict, transform: str, study: Study, fold: str,
           minimum: int, threads: int, methods: tuple[str, ...] = FITTED) -> dict:
    from xgboost import XGBRegressor

    split = manifest["folds"][fold]
    cutoff = np.datetime64(split["train"]["end_exclusive"])
    first = int(np.searchsorted(study.dates, cutoff))
    train = study.masks[fold]
    x, y = study.x[train], study.y[train]
    _, counts = np.unique(study.dates[train], return_counts=True)
    weights = np.repeat(len(y) / (len(counts) * counts), counts)
    fit_y = training_targets(y, study.dates[train], cfg.get("fit_target", "raw"))
    params = cfg["models"]
    ridge_params = params["ridge"].copy()
    ridge_params["alpha"] = float(ridge_params.pop("penalty_per_unit_fit_weight") * weights.sum())
    models = {
        "ols": LinearRegression(**params["ols"]),
        "ridge": Ridge(**ridge_params),
        "rf": RandomForestRegressor(**params["rf"], n_jobs=threads),
        "xgboost": XGBRegressor(**params["xgboost"], n_jobs=threads, device="cpu"),
        "lasso": Lasso(alpha=0.00002, precompute=True, max_iter=3000, tol=1e-6),
        "elasticnet": ElasticNet(alpha=0.00004, l1_ratio=0.5, precompute=True, max_iter=3000, tol=1e-6),
        "extratrees": ExtraTreesRegressor(**params.get("extratrees", params["rf"]), n_jobs=threads),
    }
    predictions = {}
    composite_weights = {}
    if {"direction_equal", "ic_weight"} & set(methods):
        rows = [spearman_columns(study.x[day][train[day]], study.y[day][train[day]], minimum)
                for day in daily_slices(study.dates[:first]) if train[day].any()]
        signed, mean_ic, counts = ic_weights(np.vstack(rows))
        composite_weights = {"direction_equal": np.sign(mean_ic) / len(mean_ic), "ic_weight": signed}
        train_ic = {"mean": mean_ic.tolist(), "valid_dates": counts.tolist()}
    penalized = tuple(name for name in methods if name in {"ridge", "lasso", "elasticnet"})
    native = (native_penalized(x, fit_y, weights, study.x[first:], penalized, params["ridge"]["penalty_per_unit_fit_weight"])
              if penalized and transform == "raw" else {})
    for name in methods:
        if name in composite_weights:
            predictions[name] = study.x[first:] @ composite_weights[name]
            continue
        if name in native:
            predictions[name] = native[name]
            print(f"{transform} {fold}: {name} fitted in native units and scored", flush=True)
            continue
        estimator = models[name]
        if name == "ols" and transform == "raw":
            # Rescale the OLS basis for the solve. The column space and unpenalized objective stay the same.
            scale = np.maximum(np.std(x, axis=0), np.finfo(x.dtype).tiny)
            scale[scale == np.finfo(x.dtype).tiny] = 1
            estimator.fit(x / scale, fit_y, sample_weight=weights)
            predictions[name] = estimator.predict(study.x[first:] / scale)
        else:
            estimator.fit(x, fit_y, sample_weight=weights)
            predictions[name] = estimator.predict(study.x[first:]).astype(np.float64, copy=False)
        print(f"{transform} {fold}: {name} fitted and scored", flush=True)
    receipt = score_output(output, Path("fitted") / transform / f"fold={fold}", predictions,
                           study, first, split["test"], minimum)
    return {**receipt, "training_rows": len(y), "training_dates": len(np.unique(study.dates[train])),
            "training_last_signal_date": str(study.dates[train][-1]),
            "training_last_label_known_date": str(study.known[train].max()),
            **({"training_factor_ic": train_ic} if composite_weights else {})}


def summarize(output: Path, receipts: dict, cfg: dict, manifest: dict) -> dict:
    bootstrap = cfg["scoring"]["bootstrap"]
    shared = cfg["research"]["shared_test_start"]
    records = []
    for fold in manifest["folds"]:
        daily_parts = []
        for group, by_transform in receipts.items():
            names = COMPOSITES if group == "composites" else FITTED
            for transform, folds in by_transform.items():
                relative = folds[fold]["daily_ic"]["path"]
                frame = pq.ParquetFile(output / relative).read().to_pandas().set_index("date")
                daily_parts.append(frame[list(names)].add_prefix(f"{transform}_"))
        daily = pd.concat(daily_parts, axis=1)
        for period, values in (("full", daily), ("shared_2024", daily.loc[daily.index >= shared])):
            common = values.dropna()
            for name, column in common.items():
                delta = column - common["rankx_equal_weight"]
                draws = circular_block_bootstrap_mean(delta.to_numpy(), bootstrap["block_trading_days"],
                                                      bootstrap["samples"], bootstrap["seed"])
                low, high = np.quantile(draws, [0.025, 0.975])
                std = column.std(ddof=1)
                records.append({"fold": fold, "period": period, "candidate": name, "mean_rank_ic": column.mean(),
                                "daily_icir": column.mean() / std if std > 0 else np.nan,
                                "positive_ic_fraction": (column > 0).mean(), "effective_days": len(common),
                                "own_effective_days": int(values[name].notna().sum()),
                                "undefined_days": int(values[name].isna().sum()),
                                "delta_vs_rankx_equal": delta.mean(), "delta_ci_low": low, "delta_ci_high": high})
    summary = pd.DataFrame(records)
    name = "summary.parquet" if "fitted" in receipts else "summary_composites.parquet"
    return write_partition(output, name, pa.Table.from_pandas(summary, preserve_index=False))


def run(config: Path, output: Path, stage: str, parallel: int, threads: int) -> None:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    inputs = ROOT / cfg["prepared_research"]
    input_file = inputs / "manifest.json"
    data = json.loads(input_file.read_text(encoding="utf-8"))
    if (data["config_sha256"] != sha256_file(config) or data["holdout_materialized"]
            or data["target"] != "close1d"
            or any(int(year) >= int(data["holdout_start_inclusive"][:4]) for year in data["partitions"])):
        raise ValueError("Prepared inputs must match the research-only close1d protocol")
    if (output.resolve() == inputs.resolve() or output.resolve() in inputs.resolve().parents
            or inputs.resolve() in output.resolve().parents):
        raise ValueError("Baseline outputs must be separate from prepared inputs")
    base = {"input_manifest_sha256": sha256_file(input_file), "code_sha256": sha256_file(Path(__file__)),
            "protocol": cfg["protocol"], "holdout_accessed": False}
    output.mkdir(parents=True, exist_ok=True)
    receipt_file = output / f"{stage}.json"
    with exclusive_lock(output / ".run.lock"), threadpool_limits(limits=threads, user_api="blas"):
        if receipt_file.exists():
            raise FileExistsError(receipt_file)
        if stage == "fitted":
            prior = json.loads((output / "composites.json").read_text(encoding="utf-8"))
            if any(prior[key] != value for key, value in base.items()):
                raise ValueError("Composite results came from a different protocol or implementation")
        settings = cfg["scoring"]
        minimum = settings["minimum_stocks_per_ic"]
        stage_receipts = {}
        for transform in data["transforms"]:
            study = load_study(inputs, data, transform)
            if stage == "composites":
                stage_receipts[transform] = composites(output, data, transform, study, minimum)
            else:
                def fit_fold(fold: str) -> tuple[str, dict]:
                    return fold, fitted(output, data, cfg, transform, study, fold, minimum, threads)

                with ThreadPoolExecutor(max_workers=parallel) as pool:
                    stage_receipts[transform] = dict(pool.map(fit_fold, data["folds"]))
            del study
        receipts = {stage: stage_receipts} if stage == "composites" else {
            "composites": prior["partitions"], stage: stage_receipts}
        summary_file = summarize(output, receipts, cfg, data)
        version_names = ["numpy", "scipy", "scikit-learn", "pyarrow"]
        versions = {name: version(name) for name in version_names}
        if stage == "fitted":
            import xgboost
            versions["xgboost"] = xgboost.__version__
        receipt = {**base, "stage": stage, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "library_versions": versions, "partitions": stage_receipts, "summary": summary_file}
        partial = receipt_file.with_suffix(".partial")
        partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        partial.replace(receipt_file)
    print(f"{stage}: results published to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage", required=True, choices=("composites", "fitted"))
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--threads", type=int, default=20)
    args = parser.parse_args()
    if min(args.parallel, args.threads) < 1:
        parser.error("Parallelism and thread count must be positive")
    run(args.config, args.output, args.stage, args.parallel, args.threads)


if __name__ == "__main__":
    main()
