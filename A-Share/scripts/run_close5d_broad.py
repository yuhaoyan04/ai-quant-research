"""Broader causal factor mixtures and long-only market exposure experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from quant_research.close1d_baselines import Study, score_output
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from build_close5d_sharpe_scores import ranks
from evaluate_close5d_framework import run as compare_benchmarks
from run_close5d_framework_matrix import stage, active_uncertainty
from run_close1d_research_replay import run as replay
from stage_close1d_research_replay import load_json
import run_close5d_liquidity as liquidity

CONFIG = ROOT / "config/close5d_broad_v7.yaml"


def build(cfg):
    dest = ROOT / cfg["scores"]
    if (dest / "manifest.json").exists():
        if load_json(dest / "manifest.json")["styles"] != cfg["styles"]:
            raise ValueError("Frozen score styles changed. Use a new output version.")
        return
    parent = ROOT / "data/processed/a_share_pipeline_scores_v6"
    rec = load_json(parent / "manifest.json")
    source = parent / rec["scores"]["path"]
    assert (
        not rec["holdout_accessed"] and sha256_file(source) == rec["scores"]["sha256"]
    )
    fields = ["security_id", "trade_date", "instrument_id", "available_date"]
    book = pq.read_table(
        source,
        columns=[*fields, "mix_ridge_gaussian_raw_score", "liquid_reference_score"],
    )
    keys = book.select(fields)
    dates = keys["trade_date"].to_numpy()
    assert dates.max() < np.datetime64("2025-01-01")
    prepared = ROOT / "data/processed/a_share_close1d_seasoned_inputs_v1"
    m = load_json(prepared / "manifest.json")
    assert not m["holdout_materialized"]
    groups = {
        "reversal": ["reversal_1d", "reversal_5d", "reversal_10d"],
        "riskless": [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ],
        "value": ["earnings_yield_ttm", "book_to_price_mrq", "net_cashflow_yield_ttm"],
        "quality": ["roe_proxy", "net_margin_proxy", "net_cashflow_margin_proxy"],
        "size": ["log_float_mcap"],
        "liquidity": ["amount_mean_20d", "amount_mean_60d"],
        "trend": ["trend_slope_60d", "trend_r2_60d", "momentum_quality_60d"],
        "slow": ["momentum_252d_skip21d", "momentum_126d_skip21d"],
    }
    columns = list(dict.fromkeys(c for group in groups.values() for c in group))
    parts, labels, hashes = [], [], {}
    for year in range(2020, 2025):
        spec = m["partitions"][str(year)]
        path = prepared / spec["files"]["rankx"]["path"]
        assert sha256_file(path) == spec["files"]["rankx"]["sha256"]
        parts.append(
            pq.read_table(path, columns=["trade_date", "security_id", *columns])
        )
        raw = Path(m["source_panel"]) / f"daily/year={year}/data.parquet"
        assert sha256_file(raw) == spec["source_sha256"]
        labels.append(
            pq.read_table(
                raw,
                columns=["trade_date", "security_id", "vwap5d", "label5d_known_date"],
                filters=[("label5d_known_date", "<", date(2025, 1, 1))],
            ).to_pandas()
        )
        hashes[str(year)] = spec["files"]["rankx"]["sha256"]
    features = pa.concat_tables(parts)
    assert features.select(["security_id", "trade_date"]).equals(
        keys.select(["security_id", "trade_date"])
    )
    factors = {
        name: np.mean([features[c].to_numpy() for c in group], axis=0)
        for name, group in groups.items()
    }
    factors["riskless"] *= -1
    factors["enhanced"] = ranks(book["mix_ridge_gaussian_raw_score"].to_numpy(), dates)
    factors["liquid"] = ranks(book["liquid_reference_score"].to_numpy(), dates)
    low = ROOT / "data/processed/a_share_sharpe_scores_v4/boost_extension"
    low_rec = load_json(low / "manifest.json")
    low_path = low / low_rec["scores"]["path"]
    assert (
        not low_rec["holdout_accessed"]
        and sha256_file(low_path) == low_rec["scores"]["sha256"]
    )
    low_book = pq.read_table(low_path, columns=[*fields, "boost_lowvol_score"])
    assert low_book.select(fields).equals(keys)
    factors["lowvol"] = ranks(low_book["boost_lowvol_score"].to_numpy(), dates)
    scores = {
        name: sum(factors[k] * v for k, v in mixture.items())
        for name, mixture in cfg["styles"].items()
    }
    joined = keys.to_pandas().merge(
        pd.concat(labels, ignore_index=True),
        on=["trade_date", "security_id"],
        how="left",
        validate="one_to_one",
    )
    study = Study(
        np.empty((0, 0)),
        joined.vwap5d.to_numpy(),
        dates,
        joined.label5d_known_date.to_numpy(),
        keys,
        {},
    )
    result = score_output(
        dest,
        Path("fitted"),
        scores,
        study,
        0,
        {"rows": rec["test_rows"], "eligible_rows": rec["scorable_rows"]},
        30,
    )
    manifest = {
        **rec,
        **result,
        "styles": cfg["styles"],
        "source_factors": groups,
        "strategies": {
            f"rankx_broad_{name}_vwap5d": f"{name}_score" for name in scores
        },
        "broad_config_sha256": sha256_file(CONFIG),
        "input_score_sha256": rec["scores"]["sha256"],
        "factor_sha256": hashes,
        "lowvol_score_sha256": low_rec["scores"]["sha256"],
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(cfg, workers, phase="matrix"):
    root, source = ROOT / cfg["output"], ROOT / cfg["scores"]
    source_phase = {
        "stress": "context",
        "control_stress": "context_control",
        "participation": "context_control",
        "small_participation": "context_control",
    }.get(phase, phase)
    if source_phase in {"ranking", "utility", "context", "context_control"}:
        source = ROOT / cfg[f"{source_phase}_scores"]
    names = list(load_json(source / "manifest.json")["strategies"])
    market_name = (
        f"{source_phase}_market"
        if source_phase in {"ranking", "utility", "context", "context_control"}
        else "market"
    )
    market = root / market_name
    stage([source], market, cfg["execution"], workers, names)
    policies = {
        f"{name}__{regime}": {"source": name, **cfg["base"], "exposure_mode": regime}
        for name in names
        for regime in cfg["regimes"]
    }
    if phase == "overlay":
        policies = {
            f"rankx_broad_{name}_vwap5d__overlay_{regime}_{size}": {
                "source": f"rankx_broad_{name}_vwap5d",
                **cfg["base"],
                **settings,
                "exposure_mode": regime,
                "daily_risk_overlay": True,
            }
            for name in cfg["overlay_signals"]
            for regime in cfg["overlay_regimes"]
            for size, settings in cfg["overlay_sizes"].items()
        }
    if phase == "concentration":
        policies = {
            f"rankx_broad_{name}_vwap5d__{rule}": {
                "source": f"rankx_broad_{name}_vwap5d",
                **cfg["base"],
                **settings,
                "exposure_mode": "dual_hysteresis",
            }
            for name in cfg["concentration_signals"]
            for rule, settings in cfg["concentration_variants"].items()
        }
    if phase == "sparse":
        policies = {
            f"rankx_broad_{name}_vwap5d__{rule}": {
                "source": f"rankx_broad_{name}_vwap5d",
                **cfg["base"],
                **settings,
                "exposure_mode": "dual_hysteresis",
            }
            for name in cfg["sparse_signals"]
            for rule, settings in cfg["sparse_variants"].items()
        }
    if phase == "tight":
        policies = {
            f"rankx_broad_{name}_vwap5d__tight_{rule}": {
                "source": f"rankx_broad_{name}_vwap5d",
                **cfg["base"],
                **settings,
                "exposure_mode": "dual_hysteresis",
            }
            for name in cfg["tight_signals"]
            for rule, settings in cfg["tight_variants"].items()
        }
    if phase in {"ranking", "utility", "context", "context_control"}:
        policies = {
            f"{name}__{rule}": {
                "source": name,
                **cfg["base"],
                **settings,
                "exposure_mode": "dual_hysteresis",
            }
            for name in names
            for rule, settings in cfg[
                f'{"context" if phase=="context_control" else phase}_variants'
            ].items()
        }
    if phase in {"stress", "control_stress", "participation", "small_participation"}:
        policies = {
            f'{settings["source"]}__stress_{case}_{variant}': {
                **cfg["base"],
                **settings,
                **cost,
                "exposure_mode": "dual_hysteresis",
            }
            for case, settings in cfg[
                (
                    "participation_cases"
                    if phase == "small_participation"
                    else f"{phase}_cases"
                )
            ].items()
            for variant, cost in cfg[
                (
                    f"{phase}_variants"
                    if phase in {"participation", "small_participation"}
                    else "stress_variants"
                )
            ].items()
        }
    spec = root / f"{phase}.yaml"
    if (root / phase / "manifest.json").exists():
        if yaml.safe_load(spec.read_text()) != policies:
            raise ValueError(
                "Frozen portfolio settings changed. Use a new output version."
            )
        return
    spec.write_text(yaml.safe_dump(policies, sort_keys=False))
    replay(
        market,
        root / phase,
        workers,
        ROOT / cfg["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=spec,
    )


def summarize(cfg, workers):
    root = ROOT / cfg["output"]
    liquidity.LIQUIDITY = liquidity.daily_liquidity()
    phases = [
        "matrix",
        "overlay",
        "concentration",
        "sparse",
        "ranking",
        "tight",
        "utility",
        "context",
        "context_control",
        "stress",
        "control_stress",
        "participation",
        "small_participation",
    ]
    runs = [root / phase for phase in phases] + [
        ROOT / p for p in cfg.get("additional_runs", [])
    ]
    tasks = [
        (run.parent, run.name, name)
        for run in runs
        for name in load_json(run / "manifest.json")["results"]
    ]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        pieces = list(pool.map(liquidity.footprint, tasks))
    daily = pd.DataFrame({a["strategy"]: b for a, b in pieces})
    reference = "rankx_broad_liquid_vwap5d__dual_hysteresis"
    uncertainty = active_uncertainty(daily, daily[reference])
    compare_benchmarks(ROOT / cfg["execution"]["benchmarks"], runs, root / "excess.csv")
    summary = pd.concat(
        [pd.read_csv(run / "summary.csv") for run in runs], ignore_index=True
    ).merge(pd.DataFrame([a for a, _ in pieces]), on="strategy", validate="one_to_one")
    summary = summary.join(uncertainty, on="strategy").sort_values(
        "sharpe", ascending=False
    )
    summary.to_csv(root / "comparison.csv", index=False)
    receipt = {
        "protocol": cfg["protocol"],
        "holdout_accessed": False,
        "replays": len(summary),
        "config_sha256": sha256_file(CONFIG),
        "manifests": {
            str(run.relative_to(ROOT)): sha256_file(run / "manifest.json")
            for run in runs
        },
        "files": {
            name: sha256_file(root / name) for name in ("comparison.csv", "excess.csv")
        },
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase",
        choices=[
            "build",
            "run",
            "overlay",
            "concentration",
            "sparse",
            "ranking",
            "tight",
            "utility",
            "context",
            "context_control",
            "stress",
            "control_stress",
            "participation",
            "small_participation",
            "summary",
        ],
        required=True,
    )
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--config", type=Path, default=CONFIG)
    a = p.parse_args()
    CONFIG = a.config
    cfg = yaml.safe_load(CONFIG.read_text())
    if a.phase == "build":
        build(cfg)
    elif a.phase in {
        "run",
        "overlay",
        "concentration",
        "sparse",
        "ranking",
        "tight",
        "utility",
        "context",
        "context_control",
        "stress",
        "control_stress",
        "participation",
        "small_participation",
    }:
        run(cfg, a.workers, "matrix" if a.phase == "run" else a.phase)
    else:
        summarize(cfg, a.workers)
