"""Paired, family-balanced evidence for reusable portfolio modules."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import argparse
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json
from run_framework_transfer import CONFIG
import run_close5d_liquidity as liquidity

FACTORS = ["defensive", "buffer", "inverse_volatility", "market"]


def draw_sharpes(returns, draws=2000, block=60, seed=42):
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) < block:
        raise ValueError("Complete synchronized research returns required")
    n, k = x.shape
    whole, rest = divmod(n, block)
    starts = np.random.default_rng(seed).integers(n, size=(draws, whole + bool(rest)))
    double = np.vstack([x, x])
    cs = np.vstack([np.zeros((1, k)), double]).cumsum(0)
    sq = np.vstack([np.zeros((1, k)), double * double]).cumsum(0)

    def aggregate(c):
        result = (c[starts[:, :whole] + block] - c[starts[:, :whole]]).sum(1)
        if rest:
            result += c[starts[:, -1] + rest] - c[starts[:, -1]]
        return result

    mean = aggregate(cs) / n
    variance = np.maximum((aggregate(sq) - n * mean * mean) / (n - 1), 0)
    if np.any(variance <= 0):
        raise ValueError("A bootstrap strategy has zero variance")
    sampled = mean / np.sqrt(variance) * np.sqrt(252)
    observed = x.mean(0) / x.std(0, ddof=1) * np.sqrt(252)
    return observed, sampled


def contrast_vectors(design, models, families):
    names = design.strategy.tolist()
    positions = {name: i for i, name in enumerate(names)}
    factorial = design.loc[design.phase.eq("factorial")]
    lookup = {
        (r.model, *[int(getattr(r, f)) for f in FACTORS]): r.strategy
        for r in factorial.itertuples()
    }
    per_model = {}
    for model in models:
        full = np.zeros(len(names))
        full[positions[lookup[(model, 1, 1, 1, 1)]]] = 1
        full[positions[lookup[(model, 0, 0, 0, 0)]]] = -1
        per_model[(model, "full_package")] = full
        for f in range(4):
            contrast = np.zeros(len(names))
            for others in product((0, 1), repeat=3):
                low = list(others)
                low.insert(f, 0)
                high = low.copy()
                high[f] = 1
                contrast[positions[lookup[(model, *high)]]] += 1 / 8
                contrast[positions[lookup[(model, *low)]]] -= 1 / 8
            per_model[(model, FACTORS[f])] = contrast
    weights = {
        model: 1 / (len(families) * len(group))
        for group in families.values()
        for model in group
    }
    overall = {
        effect: sum(weights[model] * per_model[(model, effect)] for model in models)
        for effect in ["full_package", *FACTORS]
    }
    return per_model, overall, lookup


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    root = ROOT / cfg["output"]
    proto = load_json(root / "protocol.json")
    assert proto["config_sha256"] == sha256_file(CONFIG)
    design = pd.read_csv(root / "design.csv")
    assert len(design) == 216 and design.strategy.is_unique
    phases = ["factorial", "controllers", "stress"]
    summaries = []
    jobs = []
    manifests = {}
    for phase in phases:
        m = load_json(root / phase / "manifest.json")
        assert (
            not m["holdout_accessed"]
            and m["sessions"] == 1212
            and m["last_mark"] == "2024-12-31"
        )
        manifests[phase] = sha256_file(root / phase / "manifest.json")
        s = pd.read_csv(root / phase / "summary.csv")
        assert set(s.strategy) == set(design.loc[design.phase.eq(phase), "strategy"])
        summaries.append(s)
        for name in s.strategy:
            assert (
                sha256_file(root / phase / name / "nav.parquet")
                == m["files"][f"{name}/nav.parquet"]
            )
            jobs.append((root, phase, name))
    liquidity.DAILY = ROOT / cfg.get("daily", str(liquidity.DAILY.relative_to(ROOT)))
    liquidity.LIQUIDITY = liquidity.daily_liquidity()
    with ProcessPoolExecutor(
        max_workers=16, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        pieces = list(pool.map(liquidity.footprint, jobs))
    footprint = pd.DataFrame([s for s, r in pieces])
    daily = pd.DataFrame({s["strategy"]: r for s, r in pieces})
    assert (
        len(daily) == 1212
        and daily.notna().all().all()
        and daily.index.max() < pd.Timestamp("2025-01-01")
    )
    stats = (
        pd.concat(summaries, ignore_index=True)
        .merge(design, on="strategy", validate="one_to_one")
        .merge(footprint.drop(columns="phase"), on="strategy", validate="one_to_one")
    )
    # The archived Sharpe must agree with the full cash-inclusive account returns.
    sr = daily.mean() / daily.std(ddof=1) * np.sqrt(252)
    np.testing.assert_allclose(stats.sharpe, stats.strategy.map(sr), rtol=0, atol=1e-12)
    stats.to_csv(root / "comparison.csv", index=False)
    daily.to_parquet(root / "daily_returns.parquet")
    design = design.set_index("strategy").loc[daily.columns].reset_index()
    per_model, overall, lookup = contrast_vectors(
        design, cfg["stock_models"], cfg["families"]
    )
    observed, sampled = draw_sharpes(daily.to_numpy())
    model_family = {model: f for f, group in cfg["families"].items() for model in group}
    indexed = stats.set_index("strategy")
    pairs = []
    component = []
    for model in cfg["stock_models"]:
        a, b = lookup[(model, 0, 0, 0, 0)], lookup[(model, 1, 1, 1, 1)]
        baseline, full = indexed.loc[a], indexed.loc[b]
        row = {
            "model": model,
            "family": model_family[model],
            "baseline_strategy": a,
            "full_strategy": b,
        }
        for key in [
            "sharpe",
            "cagr",
            "max_drawdown",
            "annual_gross_turnover",
            "mean_cash_weight",
            "mean_holdings",
            "share_fill_fraction",
            "buy_weighted_median_adv20",
            "sharpe_2020_22",
            "sharpe_2023_24",
        ]:
            row[f"baseline_{key}"] = baseline[key]
            row[f"full_{key}"] = full[key]
            row[f"delta_{key}"] = full[key] - baseline[key]
        boot = sampled @ per_model[(model, "full_package")]
        row.update(
            bootstrap_lower95=float(np.quantile(boot, 0.05)),
            bootstrap_upper95=float(np.quantile(boot, 0.95)),
        )
        pairs.append(row)
        for effect in FACTORS:
            c = per_model[(model, effect)]
            boot = sampled @ c
            component.append(
                {
                    "model": model,
                    "family": model_family[model],
                    "component": effect,
                    "mean_marginal_delta_sharpe": float(observed @ c),
                    "paired_contexts": 8,
                    "bootstrap_lower95": float(np.quantile(boot, 0.05)),
                }
            )
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(root / "model_pairs.csv", index=False)
    components = pd.DataFrame(component)
    components.to_csv(root / "component_effects.csv", index=False)
    names = list(overall)
    matrix = np.column_stack([overall[name] for name in names])
    point = observed @ matrix
    draw = sampled @ matrix
    se = draw.std(0, ddof=1)
    z = np.divide(draw - point, se, out=np.zeros_like(draw), where=se > 0)
    critical = np.quantile(z.max(1), 0.95)
    aggregate = []
    for j, effect in enumerate(names):
        model_points = np.array(
            [observed @ per_model[(model, effect)] for model in cfg["stock_models"]]
        )
        family_points = {
            f: float(np.mean([observed @ per_model[(m, effect)] for m in group]))
            for f, group in cfg["families"].items()
        }
        aggregate.append(
            {
                "component": effect,
                "family_balanced_delta_sharpe": point[j],
                "median_model_delta_sharpe": float(np.median(model_points)),
                "worst_model_delta_sharpe": float(model_points.min()),
                "improved_models": int((model_points > 0).sum()),
                "total_models": len(model_points),
                "improved_families": sum(x > 0 for x in family_points.values()),
                "total_families": len(family_points),
                "bootstrap_lower95": float(np.quantile(draw[:, j], 0.05)),
                "simultaneous_lower95_five_contrasts": float(
                    point[j] - critical * se[j]
                ),
                "family_effects": json.dumps(family_points),
            }
        )
    pd.DataFrame(aggregate).to_csv(root / "aggregate_effects.csv", index=False)
    leave = []
    for removed in cfg["families"]:
        keep = [f for f in cfg["families"] if f != removed]
        value = np.mean(
            [
                np.mean(
                    [
                        observed @ per_model[(model, "full_package")]
                        for model in cfg["families"][f]
                    ]
                )
                for f in keep
            ]
        )
        leave.append(
            {
                "excluded_family": removed,
                "remaining_family_balanced_delta_sharpe": value,
            }
        )
    pd.DataFrame(leave).to_csv(root / "leave_family_out.csv", index=False)
    controllers = []
    for model in cfg["stock_models"]:
        full_exposure = lookup[(model, 1, 1, 1, 0)]
        ridge = lookup[(model, 1, 1, 1, 1)]
        variants = {"full": full_exposure, "external_ridge": ridge}
        for row in design.loc[
            design.phase.eq("controllers") & design.model.eq(model)
        ].itertuples():
            variants[row.controller] = row.strategy
        heuristic = variants["dual_hysteresis"]
        for controller, name in variants.items():
            r = indexed.loc[name]
            controllers.append(
                {
                    "model": model,
                    "family": model_family[model],
                    "controller": controller,
                    "strategy": name,
                    "sharpe": r.sharpe,
                    "cagr": r.cagr,
                    "max_drawdown": r.max_drawdown,
                    "mean_cash_weight": r.mean_cash_weight,
                    "annual_gross_turnover": r.annual_gross_turnover,
                    "delta_vs_full": r.sharpe - indexed.loc[full_exposure].sharpe,
                    "delta_vs_heuristic": r.sharpe - indexed.loc[heuristic].sharpe,
                }
            )
    pd.DataFrame(controllers).to_csv(root / "controller_comparison.csv", index=False)
    stress = []
    for scenario in cfg["design"]["stress"]:
        subset = design.loc[
            design.phase.eq("stress")
            & design.strategy.str.contains(f"__{scenario}_full", regex=False)
        ]
        for model, g in subset.groupby("model", sort=False):
            base = g.loc[g.defensive.eq(0), "strategy"].iloc[0]
            full = g.loc[g.defensive.eq(1), "strategy"].iloc[0]
            stress.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "family": model_family[model],
                    **{
                        f"delta_{c}": indexed.loc[full, c] - indexed.loc[base, c]
                        for c in [
                            "sharpe",
                            "cagr",
                            "max_drawdown",
                            "annual_gross_turnover",
                        ]
                    },
                    "baseline_sharpe": indexed.loc[base, "sharpe"],
                    "full_sharpe": indexed.loc[full, "sharpe"],
                }
            )
    pd.DataFrame(stress).to_csv(root / "stress_pairs.csv", index=False)
    first = aggregate[0]
    receipt = {
        "protocol": cfg["protocol"],
        "completed_cases": len(stats),
        "model_count": 9,
        "family_count": 4,
        "sessions": 1212,
        "holdout_used_for_fitting_selection_or_performance": False,
        "evidence": "historical research-period transfer study, not independent forward confirmation",
        "descriptive_systematic_support": bool(
            first["improved_models"] >= 6 and first["improved_families"] >= 3
        ),
        "simultaneous_statistical_support": bool(
            first["simultaneous_lower95_five_contrasts"] > 0
        ),
        "protocol_sha256": sha256_file(root / "protocol.json"),
        "score_manifest_sha256": sha256_file(ROOT / cfg["scores"] / "manifest.json"),
        "manifests": manifests,
        "bootstrap": {
            "draws": 2000,
            "block_sessions": 60,
            "shared_dates_all_models": True,
            "family_weighting": "four families equal; members within each family equal",
            "training_and_historical_selection_uncertainty_not_removed": True,
        },
        "files": {
            name: sha256_file(root / name)
            for name in [
                "comparison.csv",
                "daily_returns.parquet",
                "model_pairs.csv",
                "component_effects.csv",
                "aggregate_effects.csv",
                "leave_family_out.csv",
                "controller_comparison.csv",
                "stress_pairs.csv",
            ]
        },
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (root / "evidence.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        pairs[
            [
                "model",
                "baseline_sharpe",
                "full_sharpe",
                "delta_sharpe",
                "delta_cagr",
                "delta_annual_gross_turnover",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(
        pd.DataFrame(aggregate).drop(columns="family_effects").to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    CONFIG = parser.parse_args().config.resolve()
    run()
