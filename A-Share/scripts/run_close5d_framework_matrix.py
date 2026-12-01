"""Run the fixed model and allocation matrix using the research-only replay."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT

from evaluate_close5d_framework import run as compare_benchmarks
from run_close1d_research_replay import run as replay
from stage_close1d_research_replay import load_json


CONFIG = ROOT / "config/close5d_framework_matrix.yaml"


@dataclass(frozen=True)
class FitJob:
    name: str
    target: str
    transform: str
    config: str
    methods: list[str]
    factor_config: str | None = None


def jobs(cfg: dict) -> list[FitJob]:
    t = cfg["training"]
    stock_inputs = t["inputs"]
    fits = [FitJob(f"{target}_{transform}" + ("_native" if transform == "raw" else ""),
                   target, transform, config, t["methods"])
            for target in t["closing_targets"] for transform, config in stock_inputs.items()
            if (target, transform) != ("close5d", "rankx")]
    fits.extend(FitJob(target, target, "rankx", stock_inputs["rankx"], t["anchor_methods"])
                for target in t["alternate_targets"])
    fits.append(FitJob("close5d_industry", "close5d", "rankx", t["industry"], t["methods"]))
    fits.append(FitJob("close5d_market_only", "close5d", "rankx", stock_inputs["rankx"], t["methods"],
                       t["market_only"]))
    return fits


def interaction_jobs(cfg: dict) -> list[FitJob]:
    training = cfg["training"]
    target, methods = training["interaction_target"], [training["interaction_method"]]
    return [FitJob(f"{target}_industry", target, "rankx", training["industry"], methods),
            FitJob(f"{target}_market_only", target, "rankx", training["inputs"]["rankx"], methods,
                   training["market_only"])]


def fit(fits: list[FitJob], destination: Path, threads: int) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    launches = []
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}
    for job in fits:
        output = destination / job.name
        if (output / "manifest.json").is_file():
            continue
        args = [sys.executable, str(ROOT / "scripts/fit_close1d_screened_rf.py"), "--output", str(output),
                "--config", str(ROOT / job.config), "--target", job.target, "--transform", job.transform,
                "--threads", str(threads), "--methods", *job.methods]
        if job.factor_config:
            args.extend(("--factor-config", str(ROOT / job.factor_config)))
        log = destination / f"{job.name}.log"
        with log.open("w", encoding="utf-8") as stream:
            launches.append((job.name, subprocess.Popen(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)))
    failed = [name for name, proc in launches if proc.wait() != 0]
    if failed:
        raise RuntimeError(f"Training failed for {', '.join(failed)}; see the score logs")


def score_sources(cfg: dict, anchors_only: bool = False) -> list[Path]:
    root = ROOT / cfg["score_root"]
    sources = [ROOT / cfg["training"]["reused_rankx_close5d"],
               *(root / target for target in cfg["training"]["alternate_targets"])]
    if not anchors_only:
        sources.extend(root / job.name for job in jobs(cfg) if job.name not in cfg["training"]["alternate_targets"])
    for source in sources:
        m = load_json(source / "manifest.json")
        if m["holdout_accessed"] or m["fold"] != "2020":
            raise ValueError(f"Expected a research-only frozen score source at {source}")
    return sources


def signal_metadata(sources: list[Path]) -> pd.DataFrame:
    meta = []
    for source in sources:
        m = load_json(source / "manifest.json")
        daily = source / m["daily_ic"]["path"]
        if sha256_file(daily) != m["daily_ic"]["sha256"]:
            raise ValueError(f"Changed rank IC file at {daily}")
        ic = pd.read_parquet(daily).mean(numeric_only=True)
        for name, score in m["strategies"].items():
            method = score.removesuffix("_score")
            meta.append({"source": name, "target": m["target"], "x_transform": m["transform"], "model": method,
                         "factor_count": len(m["factor_columns"]), "rank_ic": float(ic[method]),
                         "training_rows": m["training_rows"], "scorable_rows": m["scorable_rows"]})
    return pd.DataFrame(meta)


def stage(sources: list[Path], destination: Path, execution: dict, workers: int,
          strategy_subset: list[str] | None = None) -> None:
    if (destination / "manifest.json").is_file():
        return
    args = [sys.executable, str(ROOT / "scripts/stage_close1d_research_replay.py"),
            "--output", str(destination), "--depth",
            str(execution["portfolio_candidate_depth" if strategy_subset else "candidate_depth"]),
            "--reuse-market", str(ROOT / execution["reuse_market"]), "--workers", str(workers)]
    if execution.get("daily"):
        args.extend(("--daily", str(ROOT / execution["daily"])))
    for source in sources:
        args.extend(("--screened-scores", str(source)))
    if strategy_subset:
        args.append("--normalize-scores")
        for strategy in strategy_subset:
            args.extend(("--strategy", strategy))
    subprocess.run(args, cwd=ROOT, check=True)


def policies(cfg: dict, sources: list[Path], phase: str) -> dict:
    candidates = [name for root in sources for name in load_json(root / "manifest.json")["strategies"]]
    if len(candidates) != len(set(candidates)):
        raise ValueError("Expected unique staged score names")
    base, wide = cfg["base"], cfg["wide"]
    if phase in {"signals", "anchors", "interaction"}:
        return {f"{name}__{rule}": {"source": name, **base, **kwargs}
                for name in candidates for rule, kwargs in {"standard": {}, "wide": wide}.items()}
    if phase == "interaction_breadth":
        return {f"{name}__top_150": {"source": name, **base, **wide, **cfg["portfolio_variants"]["top_150"]}
                for name in candidates}
    portfolio_sources = [*cfg["portfolio_signals"], *cfg.get("portfolio_followups", [])]
    if set(portfolio_sources) - set(candidates) or len(set(portfolio_sources)) != len(portfolio_sources):
        raise ValueError("Missing the fixed portfolio comparison signals")
    return {f"{name}__{rule}": {"source": name, **base, **wide, **kwargs}
            for name in portfolio_sources for rule, kwargs in cfg["portfolio_variants"].items()}


def execute(cfg: dict, root: Path, sources: list[Path], phase: str, workers: int) -> None:
    destination = root / phase
    if (destination / "manifest.json").is_file():
        return
    spec = root / f"{phase}.yaml"
    spec.write_text(yaml.safe_dump(policies(cfg, sources, phase), sort_keys=False), encoding="utf-8")
    ex = cfg["execution"]
    staged = root / {"anchors": "anchor_market", "signals": "market", "portfolios": "portfolio_market",
                     "interaction": "interaction_market", "interaction_breadth": "interaction_market"}[phase]
    replay(staged, destination, workers, ROOT / ex["listing_notices"],
           slippage=ex["slippage"], st_exit_discount_bps=ex["st_exit_discount_bps"], portfolio_config=spec)


def active_uncertainty(returns: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    """Simultaneous one-sided confidence bounds using common 60-session draws."""
    active = returns.sub(benchmark.loc[returns.index], axis=0)
    values = active.to_numpy()
    if not np.isfinite(values).all() or len(values) < 60:
        raise ValueError("Expected complete synchronized research returns")
    observed = values.mean(axis=0)
    centered = values - observed
    n = len(centered)
    block, rest = divmod(n, 60)
    starts = np.random.default_rng(42).integers(n, size=(2000, block + bool(rest)))
    doubled = np.vstack([np.zeros((1, values.shape[1])), centered, centered]).cumsum(axis=0)
    full_starts = starts[:, :block]
    draws = (doubled[full_starts + 60] - doubled[full_starts]).sum(axis=1)
    if rest:
        draws += doubled[starts[:, -1] + rest] - doubled[starts[:, -1]]
    draws /= n
    stderr = draws.std(axis=0, ddof=1)
    standardized = np.divide(draws, stderr, out=np.zeros_like(draws), where=stderr > 0)
    max_t = standardized.max(axis=1)
    critical = np.quantile(max_t, .95)
    return pd.DataFrame({"active_arithmetic_annual": 252 * observed,
                         "simultaneous_lower_95": 252 * (observed - critical * stderr)},
                        index=returns.columns)


def summarize(cfg: dict, root: Path, sources: list[Path], config_path: Path) -> None:
    runs = [root / name for name in ("anchors", "signals", "portfolios", "interaction", "interaction_breadth")]
    benchmark_path = ROOT / cfg["execution"]["benchmarks"]
    compare_benchmarks(benchmark_path, runs, root / "excess.csv")
    returns = pd.read_csv(root / "excess.csv", dtype={"period": "str"})
    full = returns[returns.period.eq("all")].pivot(index="strategy", columns="benchmark",
                                                   values=["relative_return", "information_ratio"])
    full.columns = ["_".join(pair) for pair in full.columns]
    win_years = (returns[returns.period.ne("all")].assign(beats=lambda x: x.relative_return > 0)
                 .pivot_table(index="strategy", columns="benchmark", values="beats", aggfunc="sum"))
    win_years.columns = [f"win_years_{benchmark}" for benchmark in win_years]
    records, strategy_returns = [], {}
    for run in runs:
        m = load_json(run / "manifest.json")
        for name, policy in m["portfolios"].items():
            nav = pd.read_parquet(run / name / "nav.parquet", columns=["trade_date", "return"])
            strategy_returns[name] = pd.Series(nav["return"].to_numpy(), index=pd.to_datetime(nav.trade_date))
            years = pd.to_datetime(nav.trade_date).dt.year
            periods = [nav.loc[mask, "return"] for mask in (years.lt(2023), years.ge(2023))]
            first, second = (np.sqrt(252) * p.mean() / p.std(ddof=1) if p.std(ddof=1) else np.nan for p in periods)
            records.append({"strategy": name, "source": policy["source"], "rule": name.split("__", 1)[1],
                            **{k: policy[k] for k in ("top_k", "exit_rank", "weight_band", "weighting",
                                                      "output_transform", "capacity_penalty_bps", "minimum_amount_20d")},
                            "sharpe_2020_22": first, "sharpe_2023_24": second,
                            "min_period_sharpe": np.minimum(first, second)})
    totals = pd.concat([pd.read_csv(p / "summary.csv") for p in runs], ignore_index=True)
    benchmark = pd.read_parquet(benchmark_path).query("return_type == 'total_return'")
    levels = benchmark.pivot(index="tradeDate", columns="benchmark", values="close").sort_index()
    levels.index = pd.to_datetime(levels.index, format="%Y%m%d")
    uncertainty = [active_uncertainty(pd.DataFrame(strategy_returns), series).add_suffix(f"_{name}")
                   for name, series in levels.pct_change(fill_method=None).items()]
    result = (totals.merge(pd.DataFrame(records), on="strategy", validate="one_to_one")
              .merge(signal_metadata(sources), on="source", validate="many_to_one")
              .join(pd.concat([full, win_years, *uncertainty], axis=1), on="strategy", validate="one_to_one"))
    if len(result) != len(totals):
        raise ValueError("Replay results are missing their matrix classifications")
    result.sort_values("sharpe", ascending=False).to_csv(root / "comparison.csv", index=False)
    receipt = {"protocol": cfg["protocol"], "holdout_accessed": False,
               "signals": result.source.nunique(), "replays": len(result),
               "config_sha256": sha256_file(config_path),
               "score_receipts": {str(p.relative_to(ROOT)): sha256_file(p / "manifest.json") for p in sources},
               "artifacts": {name: sha256_file(root / name) for name in ("comparison.csv", "excess.csv")},
               "evidence": {run.name: sha256_file(run / "manifest.json") for run in runs}}
    partial = root / "matrix.partial"
    partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    partial.replace(root / "matrix.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--phase", choices=("fit", "anchors", "stage", "signals", "portfolios", "interaction",
                                            "interaction_breadth", "excess", "all"),
                        default="all")
    parser.add_argument("--threads", type=int, default=9)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.threads < 1 or args.workers < 1:
        parser.error("Thread and worker counts must be positive")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    phase = args.phase
    if phase in {"fit", "all"}:
        fit(jobs(cfg), ROOT / cfg["score_root"], args.threads)
    if phase == "fit":
        return
    root = ROOT / cfg["result_root"]
    root.mkdir(parents=True, exist_ok=True)
    score_root = ROOT / cfg["score_root"]
    extra_jobs = interaction_jobs(cfg)
    extra_sources = [score_root / job.name for job in extra_jobs]
    if phase in {"all", "interaction"}:
        fit(extra_jobs, score_root, args.threads)
        stage(extra_sources, root / "interaction_market", cfg["execution"], args.workers)
        execute(cfg, root, extra_sources, "interaction", args.workers)
    if phase in {"all", "interaction_breadth"}:
        execute(cfg, root, extra_sources, "interaction_breadth", args.workers)
    if phase == "interaction_breadth":
        return
    if phase == "interaction":
        return
    anchors = score_sources(cfg, anchors_only=True)
    if phase in {"all", "anchors"}:
        stage(anchors, root / "anchor_market", cfg["execution"], args.workers)
        execute(cfg, root, anchors, "anchors", args.workers)
    if phase == "anchors":
        return
    sources = score_sources(cfg)
    core = [source for source in sources if source not in anchors]
    if phase in {"all", "stage"}:
        stage(core, root / "market", cfg["execution"], args.workers)
    for step in ("signals", "portfolios"):
        if phase in {"all", step}:
            if step == "portfolios":
                selected = [*cfg["portfolio_signals"], *cfg.get("portfolio_followups", [])]
                stage(sources, root / "portfolio_market", cfg["execution"], args.workers, selected)
            execute(cfg, root, core if step == "signals" else sources, step, args.workers)
    if phase in {"all", "excess"}:
        summarize(cfg, root, [*sources, *extra_sources], args.config)


if __name__ == "__main__":
    main()
