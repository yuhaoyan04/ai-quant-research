"""Run a bounded research matrix for improved net Sharpe."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT

from evaluate_close5d_framework import run as compare_benchmarks
from run_close1d_research_replay import run as replay
from run_close5d_framework_matrix import active_uncertainty, signal_metadata, stage
from stage_close1d_research_replay import load_json

CONFIG = ROOT / "config/close5d_sharpe_matrix.yaml"
PHASES = ("controls", "models", "extensions", "followup", "boost", "regime", "long_controls")


def sources(cfg: dict, phase: str) -> list[Path]:
    root = ROOT / cfg["score_root"]
    if phase == "controls":
        return [*(ROOT / p for p in cfg["anchors"]), root / "ensembles"]
    if phase == "extensions":
        return [root / name for name in cfg["extensions"]]
    if phase == "long_controls":
        return [root / name for name in ("vwap10d", "vwap20d")]
    if phase in {"followup", "regime"}:
        return [root / "ensembles", root / "defensive_extension"]
    if phase == "boost":
        return [root / "boost_extension"]
    models = yaml.safe_load((ROOT / cfg["model_config"]).read_text(encoding="utf-8"))["models"]
    return [root / key for key in (*models, "risk")]


def execute(cfg: dict, root: Path, phase: str, workers: int) -> None:
    dest = root / phase
    if (dest / "manifest.json").exists():
        return
    batch = sources(cfg, phase)
    signals = []
    for path in batch:
        m = load_json(path / "manifest.json")
        if m["holdout_accessed"] or m["fold"] != "2020":
            raise ValueError(f"Invalid training receipt at {path}")
        signals.extend(m["strategies"])
    if len(set(signals)) != len(signals):
        raise ValueError("Duplicate model score identifier")
    if phase in {"followup", "regime", "long_controls"}:
        names = cfg[f"{phase}_signals"]
        if set(names) - set(signals):
            raise ValueError("Missing a declared follow-up score")
        signals = names
    ex = cfg["execution"]
    market = root / {"regime": "followup_market", "long_controls": "extensions_market"}.get(phase, f"{phase}_market")
    stage(batch, market, ex, workers, signals)
    policies = {}
    for signal in signals:
        basis = {"source": signal, **cfg["base"]}
        if phase in {"regime", "long_controls"}:
            for name, overrides in cfg[f"{phase}_variants"].items():
                policies[f"{signal}__{name}"] = {**basis, **overrides}
            continue
        if phase in {"followup", "boost"}:
            followup = cfg["followup_variants"]
            for name in (followup if phase == "followup" else cfg["boost_variants"]):
                policies[f"{signal}__{name}"] = {**basis, **followup[name]}
            continue
        policies[f"{signal}__equal"] = basis
        policies[f"{signal}__rank_risk"] = {**basis, **cfg["optimizer"]}
        if phase == "extensions":
            for name, overrides in cfg.get("extension_variants", {}).items():
                policies[f"{signal}__{name}"] = {**basis, **overrides}
        if phase == "controls" and signal in cfg["control_signals"]:
            for name, overrides in cfg["control_variants"].items():
                policies[f"{signal}__{name}"] = {**basis, **overrides}
    spec = root / f"{phase}.yaml"
    spec.write_text(yaml.safe_dump(policies, sort_keys=False), encoding="utf-8")
    replay(market, dest, workers, ROOT / ex["listing_notices"], slippage=ex["slippage"],
           st_exit_discount_bps=ex["st_exit_discount_bps"], portfolio_config=spec)


def summarize(cfg: dict, root: Path, config: Path, phases: list[str]) -> None:
    runs = [root / phase for phase in phases]
    official = ROOT / cfg["execution"]["benchmarks"]
    compare_benchmarks(official, runs, root / "excess.csv")
    table = pd.read_csv(root / "excess.csv", dtype={"period": str})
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
            logs[name] = pd.Series(nav["return"].to_numpy(), index=dates)
            grouped = nav.groupby(dates.dt.year.ge(2023))["return"].agg(["mean", "std"])
            early, late = (np.sqrt(252) * grouped["mean"] / grouped["std"]).tolist()
            results.append({"strategy": name, "phase": run.name, "source": policy["source"], "rule": name.split("__", 1)[1],
                            "top_k": policy["top_k"], "exit_rank": policy["exit_rank"], "sharpe_2020_22": early,
                            "sharpe_2023_24": late, "min_period_sharpe": min(early, late)})
    benchmark = pd.read_parquet(official).query("return_type == 'total_return'")
    levels = benchmark.pivot(index="tradeDate", columns="benchmark", values="close").sort_index()
    levels.index = pd.to_datetime(levels.index, format="%Y%m%d")
    daily = pd.DataFrame(logs)
    inference = [active_uncertainty(daily, series).add_suffix(f"_{name}")
                 for name, series in levels.pct_change(fill_method=None).items()]
    baseline = "rankx_extratrees_vwap5d_industry_sector__equal"
    if baseline in daily:
        inference.append(active_uncertainty(daily, daily[baseline]).add_suffix("_previous_candidate"))
    metadata = signal_metadata(list(dict.fromkeys(p for phase in phases for p in sources(cfg, phase))))
    totals = pd.concat([pd.read_csv(p / "summary.csv") for p in runs], ignore_index=True)
    combined = (totals.merge(pd.DataFrame(results), on="strategy", validate="one_to_one")
                .merge(metadata, on="source", validate="many_to_one")
                .join(pd.concat([full, counts, *inference], axis=1), on="strategy", validate="one_to_one"))
    if len(combined) != len(totals) or not combined.strategy.is_unique:
        raise ValueError("Incomplete Sharpe research classification")
    s, t = combined.sharpe.to_numpy(), combined.annual_gross_turnover.to_numpy()
    combined["pareto_sharpe_turnover"] = ~((s[:, None] >= s) & (t[:, None] <= t)
                                            & ((s[:, None] > s) | (t[:, None] < t))).any(axis=0)
    combined.sort_values("sharpe", ascending=False).to_csv(root / "comparison.csv", index=False)
    receipt = {"protocol": cfg["protocol"], "holdout_accessed": False, "config_sha256": sha256_file(config),
               "signals": combined.source.nunique(), "replays": len(combined),
               "artifacts": {name: sha256_file(root / name) for name in ("comparison.csv", "excess.csv")},
               "evidence": {run.name: sha256_file(run / "manifest.json") for run in runs}}
    scratch = root / "matrix.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    scratch.replace(root / "matrix.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--phase", choices=(*PHASES, "summary"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use positive worker count")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = ROOT / cfg["result_root"]
    root.mkdir(parents=True, exist_ok=True)
    if args.phase == "summary":
        summarize(cfg, root, args.config, list(PHASES))
    else:
        execute(cfg, root, args.phase, args.workers)
