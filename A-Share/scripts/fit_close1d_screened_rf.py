"""Fit fixed model candidates on the screened primary close1d research split."""

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
import yaml

from quant_research.close1d_baselines import fitted, load_study
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT

from stage_close1d_research_replay import DATA, SPLIT, load_json


CONFIG = ROOT / "config/close1d_screened.yaml"
OUTPUT = DATA / "a_share_close1d_screened_rf_v4"
METHODS = ("ols", "ridge", "lasso", "elasticnet", "rf", "extratrees", "xgboost", "direction_equal", "ic_weight")
TARGETS = tuple(f"{price}{days}d" for price in ("close", "open", "vwap") for days in (1, 5))
LONG_TARGETS = ("vwap10d", "vwap20d")


def research_target(study, manifest: dict, target: str, label_source: Path | None = None) -> tuple:
    """Join matured returns without changing the screened cross section."""
    if target not in (TARGETS if label_source is None else (*TARGETS, *LONG_TARGETS)):
        raise ValueError(f"Unsupported research target {target}")
    suffix = re.search(r"\d+d$", target).group(0)
    exit_date = f"exit{suffix}_date"
    known_date = f"label{suffix}_known_date"
    source = Path(manifest["source_panel"])
    end = date.fromisoformat(manifest["holdout_start_inclusive"])
    raw = load_json((label_source or source) / "manifest.json")
    if label_source and (raw["holdout_accessed"] or raw["research_end_exclusive"] != str(end)
                         or set(raw["partitions"]) != set(manifest["partitions"])):
        raise ValueError("Supplemental VWAP labels must use the sealed research range")
    blocks = []
    for year, partition in sorted(manifest["partitions"].items()):
        part = f"daily/year={year}/data.parquet"
        path = source / part
        if label_source:
            receipt = raw["partitions"][year]
            path, expected = label_source / receipt["path"], receipt["sha256"]
        else:
            expected = partition["source_sha256"]
            if raw["partitions"][part]["sha256"] != expected:
                raise ValueError(f"Target receipt changed in {year}")
        if sha256_file(path) != expected:
            raise ValueError(f"Target source changed in {year}")
        blocks.append(pq.read_table(
            path, columns=["trade_date", "security_id", "entry_date", exit_date, known_date, target],
            filters=[(known_date, "<", end)],
        ).to_pandas(date_as_object=False))
    joined = study.keys.to_pandas(date_as_object=False).merge(pd.concat(blocks, ignore_index=True),
        on=["trade_date", "security_id"], how="left", validate="one_to_one")
    y = joined[target].to_numpy(copy=True)
    known = joined[known_date].to_numpy()
    valid = np.isfinite(y)
    if not ((joined.available_date.eq(joined.entry_date) & joined.entry_date.lt(joined[exit_date])
             & joined[exit_date].lt(joined[known_date]) & joined[known_date].lt(pd.Timestamp(end)))[valid]).all():
        raise ValueError(f"Invalid timing for {target}")
    y[~valid] = np.nan
    adjusted, masks = deepcopy(manifest), {}
    for fold, split in adjusted["folds"].items():
        cutoff = np.datetime64(split["train"]["end_exclusive"])
        masks[fold] = valid & (study.dates < cutoff) & (known < cutoff)
        split["train"]["eligible_rows"] = int(masks[fold].sum())
        split["test"]["eligible_rows"] = int((valid & (study.dates >= cutoff)).sum())
    return replace(study, y=y, known=known, masks=masks), adjusted


def run(output: Path, threads: int, config: Path = CONFIG, transform: str = "rankx",
        method: str = "rf", rf_depth: int | None = None, horizon: int = 1,
        factor_config: Path | None = None, suite: bool = False, target: str | None = None,
        methods: tuple[str, ...] | None = None, model_spec: Path | None = None, label_source: Path | None = None) -> None:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    inputs = ROOT / cfg["prepared_research"]
    input_file = inputs / "manifest.json"
    input_digest = sha256_file(input_file)
    manifest = load_json(input_file)
    config_digest = sha256_file(config)
    if (manifest["config_sha256"] != config_digest or manifest["holdout_materialized"]
            or manifest["holdout_start_inclusive"] != "2025-01-01"
            or manifest["cross_section"] != "known_non_st_and_no_listing_restriction"
            or not manifest["listing_notices_sha256"]
            or any(int(y) >= 2025 for y in manifest["partitions"])):
        raise ValueError("Expected screened research-only input from the fixed protocol")
    if output.resolve() == inputs or inputs in output.resolve().parents:
        raise ValueError("Score output must be separate from the feature input")
    with exclusive_lock(output / ".fit.lock"), threadpool_limits(limits=threads, user_api="blas"):
        path = output / "manifest.json"
        if path.exists():
            raise FileExistsError(path)
        if rf_depth is not None:
            if method != "rf" or rf_depth < 1:
                raise ValueError("A positive RF depth override requires the RF method")
            cfg["models"]["rf"]["max_depth"] = rf_depth
        suffix = f"_depth{rf_depth}" if rf_depth is not None else ""
        study = load_study(inputs, manifest, transform)
        target = target or f"close{horizon}d"
        if target != "close1d":
            study, manifest = research_target(study, manifest, target, label_source)
            suffix += "_5d" if target == "close5d" else f"_{target}"
        if manifest.get("industry_relative_factors"):
            suffix += "_industry"
        factors = manifest["factor_columns"]
        factor_digest = sha256_file(factor_config) if factor_config is not None else None
        if factor_config is not None:
            spec = yaml.safe_load(factor_config.read_text(encoding="utf-8"))
            name = spec["name"]
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or ("include" in spec) == ("exclude" in spec):
                raise ValueError("A factor selection requires a name and exactly one include or exclude list")
            names = spec.get("include", spec.get("exclude"))
            if not names or len(set(names)) != len(names) or set(names) - set(factors):
                raise ValueError("Factor selection must contain unique prepared factor names")
            selected = spec["include"] if "include" in spec else [factor for factor in factors if factor not in names]
            if not selected:
                raise ValueError("The model requires at least one factor")
            study = replace(study, x=study.x[:, [factors.index(factor) for factor in selected]])
            factors = selected
            suffix += f"_{name}"
        requested = methods or (METHODS if suite else (method,))
        if len(set(requested)) != len(requested) or set(requested) - set(METHODS):
            raise ValueError("Expected unique fixed methods")
        if suite or methods is not None:
            cfg["models"]["xgboost"].update(n_estimators=160, max_bin=64)
        spec_digest = sha256_file(model_spec) if model_spec is not None else None
        start = "2010-01-04"
        if model_spec is not None:
            spec = yaml.safe_load(model_spec.read_text(encoding="utf-8"))
            name = spec["name"]
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or requested != (spec["method"],):
                raise ValueError("A model specification requires a matching single method and distinct name")
            suffix += f"_{name}"
            method_name = spec["method"]
            models = cfg["models"]
            base = models["rf"] if method_name == "extratrees" else models[method_name]
            models[method_name] = {**base, **spec.get("params", {})}
            cfg["fit_target"] = spec.get("target_transform", "raw")
            start = str(spec.get("train_start", start))
            if cfg["fit_target"] not in {"raw", "rank", "demeaned"} or not date(2010, 1, 4) <= date.fromisoformat(start) < date(2020, 1, 1):
                raise ValueError("Invalid training window or target transform")
            masks = {fold: mask & (study.dates >= np.datetime64(start)) for fold, mask in study.masks.items()}
            study = replace(study, masks=masks)
        strategies = {f"{transform}_{candidate}{suffix}": f"{candidate}_score" for candidate in requested}
        print(f"Fitting {', '.join(strategies)} on {int(study.masks[SPLIT].sum()):,} training rows", flush=True)
        result = fitted(output, manifest, cfg, transform, study, SPLIT,
                        cfg["scoring"]["minimum_stocks_per_ic"], threads, methods=requested)
        if sha256_file(input_file) != input_digest or sha256_file(config) != config_digest:
            raise ValueError("Screened inputs or fit configuration changed during the run")
        if factor_config is not None and sha256_file(factor_config) != factor_digest:
            raise ValueError("Factor selection changed during the run")
        if model_spec is not None and sha256_file(model_spec) != spec_digest:
            raise ValueError("Model specification changed during the run")
        receipt = {
            "holdout_accessed": False, "listing_notices_sha256": manifest["listing_notices_sha256"],
            "minimum_listing_age_days": manifest.get("minimum_listing_age_days", 0),
            "listing_age_source_sha256": manifest.get("listing_age_source_sha256"),
            "prepared_manifest_sha256": input_digest, "config_sha256": config_digest,
            "runner_sha256": sha256_file(Path(__file__)), "fold": SPLIT, "transform": transform,
            "model_parameters": {candidate: cfg["models"][candidate] for candidate in requested if candidate in cfg["models"]},
            "target": target,
            "fit_target": cfg.get("fit_target", "raw"), "training_start": start, "model_spec_sha256": spec_digest,
            "label_manifest_sha256": sha256_file(label_source / "manifest.json") if label_source else None,
            "factor_columns": factors, "factor_config_sha256": factor_digest,
            "strategies": strategies, **result,
        }
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        partial.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--transform", choices=("raw", "rankx", "zscore"), default="rankx")
    parser.add_argument("--method", choices=METHODS, default="rf")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--rf-depth", type=int)
    parser.add_argument("--horizon", type=int, choices=(1, 5), default=1)
    parser.add_argument("--target", choices=(*TARGETS, *LONG_TARGETS))
    parser.add_argument("--factor-config", type=Path)
    parser.add_argument("--model-spec", type=Path)
    parser.add_argument("--label-source", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("At least one thread is required")
    run(args.output, args.threads, args.config, args.transform, args.method, args.rf_depth, args.horizon,
        args.factor_config, args.suite, args.target, tuple(args.methods) if args.methods else None, args.model_spec,
        args.label_source)
