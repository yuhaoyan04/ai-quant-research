"""Compare predictor transforms and low-turnover allocations on a fixed five-sleeve account."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from quant_research.close1d_preprocessing import SECTOR_CONTEXT, TAIL_CONTEXT
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT

from evaluate_close5d_framework import run as compare_benchmarks
from run_close1d_research_replay import run as replay
from run_close5d_framework_matrix import FitJob, active_uncertainty, fit, signal_metadata, stage
from stage_close1d_research_replay import load_json


CONFIG = ROOT / "config/close5d_frontier_matrix.yaml"
PHASES = ("anchors", "base", "features", "synthesis", "feature_breadth", "sector_refinement")
REUSE = {"synthesis": "anchors", "feature_breadth": "features", "sector_refinement": "features"}


def feature_jobs(cfg: dict, root: Path) -> list[FitJob]:
    prepared = yaml.safe_load((ROOT / cfg["features"]).read_text(encoding="utf-8"))["prepared_research"]
    m = load_json(ROOT / prepared / "manifest.json")
    sector = [*(f"industry_relative_{name}" for name in m["industry_relative_factors"]), *SECTOR_CONTEXT]
    groups = {"sector": list(TAIL_CONTEXT), "tail": sector, "both": []}
    specs = root / "factor_sets"
    specs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for group, excluded in groups.items():
        path = specs / f"{group}.yaml"
        if excluded:
            path.write_text(yaml.safe_dump({"name": group, "exclude": excluded}), encoding="utf-8")
        jobs.extend(FitJob(f"{group}_{x}", "vwap5d", x, cfg["features"], ["extratrees"], str(path) if excluded else None)
                    for x in ("raw", "rankx", "zscore"))
    return jobs


def sources(cfg: dict, phase: str) -> list[Path]:
    phase = REUSE.get(phase, phase)
    if phase == "anchors":
        return [ROOT / item for item in cfg["archived_anchors"]]
    root = ROOT / cfg["score_root"]
    if phase == "base":
        return [root / f"base_{x}" for x in cfg["base_inputs"]]
    return [root / f"{group}_{x}" for group in ("sector", "tail", "both") for x in ("raw", "rankx", "zscore")]


def execute(cfg: dict, root: Path, phase: str, workers: int) -> None:
    dest = root / phase
    if (dest / "manifest.json").exists():
        return
    batch = sources(cfg, phase)
    signals = []
    for path in batch:
        m = load_json(path / "manifest.json")
        if m["holdout_accessed"] or m["target"] != "vwap5d" or m["fold"] != "2020":
            raise ValueError(f"Invalid research score receipt at {path}")
        signals.extend(m["strategies"])
    if len(set(signals)) != len(signals):
        raise ValueError("Duplicate scores across staged inputs")
    ex, baseline = cfg["execution"], cfg["base"]
    market = root / f"{REUSE.get(phase, phase)}_market"
    stage(batch, market, ex, workers, signals)
    policies = {}
    for source in signals:
        reference = {"source": source, **baseline}
        if phase == "synthesis":
            if source in cfg["turnover_signals"]:
                for name, overrides in cfg["synthesis_variants"].items():
                    policies[f"{source}__{name}"] = {**reference, **overrides}
            continue
        if phase == "feature_breadth":
            policies[f"{source}__top_250"] = {**reference, **cfg["turnover_variants"]["top_250"]}
            continue
        if phase == "sector_refinement":
            if source == cfg[phase]["source"]:
                for name in cfg[phase]["variants"]:
                    policies[f"{source}__{name}"] = {**reference, **cfg["synthesis_variants"][name]}
            continue
        policies[source + "__equal"] = reference
        for y in ("raw", "zscore", "rank"):
            policies[f"{source}__tilt_{y}"] = {**reference, "output_transform": y, "weighting": "score_tilt"}
            policies[f"{source}__opt_{y}"] = {**reference, **cfg["optimizer"], "output_transform": y}
        if source in cfg["turnover_signals"]:
            for name, overrides in cfg["turnover_variants"].items():
                policies[f"{source}__{name}"] = {**reference, **overrides}
    if phase == "anchors":
        anchor = "rankx_extratrees_vwap5d"
        policies[f"{anchor}__opt_rank_no_capacity"] = {
            "source": anchor, **baseline, "output_transform": "rank",
        }
    spec = root / f"{phase}.yaml"
    spec.write_text(yaml.safe_dump(policies, sort_keys=False), encoding="utf-8")
    replay(market, dest, workers, ROOT / ex["listing_notices"], slippage=ex["slippage"],
           st_exit_discount_bps=ex["st_exit_discount_bps"], portfolio_config=spec)


def summarize(cfg: dict, root: Path, config: Path) -> None:
    runs = [root / phase for phase in PHASES]
    official = ROOT / cfg["execution"]["benchmarks"]
    parts = []
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary) / "benchmark_comparison.csv"
        for run in runs:
            compare_benchmarks(official, [run], scratch)
            block = pd.read_csv(scratch, dtype={"period": str})
            block["strategy"] = run.name + "__" + block.strategy
            parts.append(block)
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(root / "excess.csv", index=False)
    full = table[table.period.eq("all")].pivot(index="strategy", columns="benchmark",
                                               values=["relative_return", "information_ratio"])
    full.columns = ["_".join(pair) for pair in full.columns]
    counts = (table[table.period.ne("all")].assign(won=lambda x: x.relative_return > 0)
              .pivot_table(index="strategy", columns="benchmark", values="won", aggfunc="sum").add_prefix("win_years_"))
    results, logs = [], {}
    for run in runs:
        for name, policy in load_json(run / "manifest.json")["portfolios"].items():
            nav = pd.read_parquet(run / name / "nav.parquet", columns=["trade_date", "return"])
            dates = pd.to_datetime(nav.trade_date)
            case = f"{run.name}__{name}"
            logs[case] = pd.Series(nav["return"].to_numpy(), index=dates)
            sharpe = nav.groupby(dates.dt.year.ge(2023))["return"].agg(["mean", "std"])
            split = (np.sqrt(252) * sharpe["mean"] / sharpe["std"]).tolist()
            results.append({"strategy": case, "phase": run.name, "source": policy["source"], "rule": name.split("__", 1)[1],
                            "signal_id": REUSE.get(run.name, run.name) + "__" + policy["source"],
                            "top_k": policy["top_k"], "exit_rank": policy["exit_rank"],
                            "weight_band": policy["weight_band"], "sharpe_2020_22": split[0],
                            "sharpe_2023_24": split[1], "min_period_sharpe": min(split)})
    benchmark = pd.read_parquet(official).query("return_type == 'total_return'")
    levels = benchmark.pivot(index="tradeDate", columns="benchmark", values="close").sort_index()
    levels.index = pd.to_datetime(levels.index, format="%Y%m%d")
    daily = pd.DataFrame(logs)
    inference = [active_uncertainty(daily, series).add_suffix(f"_{name}")
                 for name, series in levels.pct_change(fill_method=None).items()]
    previous = "anchors__rankx_extratrees_vwap5d__equal"
    inference.append(active_uncertainty(daily, daily[previous]).add_suffix("_previous_candidate"))
    metadata = []
    for phase in PHASES:
        for path in sources(cfg, phase):
            group = (path.name.split("_", 1)[0] if REUSE.get(phase, phase) == "features"
                     else {"vwap5d_industry": "industry_relative", "vwap5d_market_only": "market"}.get(path.name, "native"))
            metadata.append(signal_metadata([path]).assign(phase=phase, factor_group=group))
    totals = pd.concat([pd.read_csv(p / "summary.csv").assign(strategy=lambda rows: p.name + "__" + rows.strategy)
                        for p in runs], ignore_index=True)
    combined = (totals.merge(pd.DataFrame(results), on="strategy", validate="one_to_one")
                .merge(pd.concat(metadata, ignore_index=True), on=["phase", "source"], validate="many_to_one")
                .join(pd.concat([full, counts, *inference], axis=1), on="strategy", validate="one_to_one"))
    if len(combined) != len(totals):
        raise ValueError("Missing portfolio or signal classification")
    s, t = combined.sharpe.to_numpy(), combined.annual_gross_turnover.to_numpy()
    dominated = ((s[:, None] >= s) & (t[:, None] <= t) & ((s[:, None] > s) | (t[:, None] < t))).any(axis=0)
    combined["pareto_sharpe_turnover"] = ~dominated
    combined.sort_values("sharpe", ascending=False).to_csv(root / "comparison.csv", index=False)
    receipt = {"protocol": cfg["protocol"], "holdout_accessed": False, "config_sha256": sha256_file(config),
               "signals": combined.signal_id.nunique(), "replays": len(combined),
               "artifacts": {name: sha256_file(root / name) for name in ("comparison.csv", "excess.csv")},
               "evidence": {run.name: sha256_file(run / "manifest.json") for run in runs}}
    temporary = root / "matrix.partial"
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "matrix.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--phase", choices=(*PHASES, "summary", "all"), default="all")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.threads < 1 or args.workers < 1:
        parser.error("Use positive thread and worker counts")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root, score_root = (ROOT / cfg[name] for name in ("result_root", "score_root"))
    root.mkdir(parents=True, exist_ok=True)
    for phase in PHASES:
        if args.phase not in {phase, "all"}:
            continue
        if phase == "base":
            fit([FitJob(f"base_{x}", "vwap5d", x, config, ["ridge", "rf", "extratrees"])
                 for x, config in cfg["base_inputs"].items()], score_root, args.threads)
        elif phase == "features":
            fit(feature_jobs(cfg, root), score_root, args.threads)
        execute(cfg, root, phase, args.workers)
    if args.phase in {"summary", "all"}:
        summarize(cfg, root, args.config)


if __name__ == "__main__":
    main()
