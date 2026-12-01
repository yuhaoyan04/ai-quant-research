"""Replay liquid, concentrated portfolio alternatives and report their actual capacity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT

from evaluate_close5d_framework import run as compare_benchmarks
from run_close1d_research_replay import run as replay
from run_close5d_framework_matrix import active_uncertainty, stage
from stage_close1d_research_replay import load_json

CONFIG = ROOT / "config/close5d_liquidity_matrix.yaml"
DAILY = ROOT / "data/processed/a_share_daily_20100104_20261125_v1"
LIQUIDITY = None


def update_policies(cfg, phase, signals):
    policies = {}
    for source in signals:
        family = next(f for k, f in cfg["families"].items() if
                      source == f["source"] or source.startswith(f"rankx_{k}_"))
        base = {"source": source, **cfg["base"], "exposure_mode": family["exposure_mode"]}
        variants = cfg[f"{phase}_variants"]
        if phase == "hard" and family["exposure_mode"] == "dual_hysteresis":
            variants = {**variants, "k450_ref": {"top_k": 450, "exit_rank": 1450}, "k250": {},
                        "k350": {"top_k": 350, "exit_rank": 1150}}
        for rule, settings in variants.items():
            policies[f"{source}__{rule}"] = {**base, **settings}
    return policies


def execute(cfg, root, phase, workers):
    dest = root / phase
    if (dest / "manifest.json").exists():
        return
    if phase in {"hard", "refine", "capacity", "low_floors"}:
        sources = [ROOT / v["scores"] for v in cfg["families"].values()]
        signals = [v["source"] for v in cfg["families"].values()]
        if phase in {"capacity", "low_floors"}:
            signals = [cfg["families"]["boost"]["source"]]
    else:
        sources = [ROOT / cfg["soft_scores"]]
        signals = list(load_json(sources[0] / "manifest.json")["strategies"])
        if phase in {"combination", "final_band", "final_stress"}:
            if set(cfg[f"{phase}_signals"]) - set(signals):
                raise ValueError("Missing a selected liquidity signal")
            signals = cfg[f"{phase}_signals"]
    ex = cfg["execution"]
    market = root / {"refine": "hard_market", "capacity": "hard_market", "low_floors": "hard_market",
                     "combination": "soft_market", "final_band": "soft_market", "final_stress": "soft_market"}.get(
        phase, f"{phase}_market")
    stage(sources, market, ex, workers, signals)
    spec = root / f"{phase}.yaml"
    spec.write_text(yaml.safe_dump(update_policies(cfg, phase, signals), sort_keys=False), encoding="utf-8")
    replay(market, dest, workers, ROOT / ex["listing_notices"], slippage=ex["slippage"],
           st_exit_discount_bps=ex["st_exit_discount_bps"], portfolio_config=spec)


def daily_liquidity() -> pd.DataFrame:
    manifest = load_json(DAILY / "manifest.json")
    frames = []
    for year in range(2020, 2025):
        key = f"daily/year={year}/data.parquet"
        p = DAILY / key
        if sha256_file(p) != manifest["partitions"][key]["sha256"]:
            raise ValueError("Changed daily liquidity input")
        frames.append(pq.ParquetFile(p).read(columns=["trade_date", "security_id", "amount_mean_20d", "volume"]).to_pandas())
    result = pd.concat(frames, ignore_index=True).set_index(["trade_date", "security_id"])
    if not result.index.is_unique:
        raise ValueError("Duplicate daily liquidity keys")
    return result


def weighted_median(values, weights) -> float:
    good = np.isfinite(values) & (values > 0) & (weights > 0)
    if not good.any():
        return float("nan")
    values, weights = values[good], weights[good]
    order = np.argsort(values, kind="stable")
    where = np.searchsorted(np.cumsum(weights[order]), weights.sum() * .5)
    return float(values[order[where]])


def footprint(task):
    root, phase, name = task
    path = root / phase / name
    ledger = pd.read_parquet(path / "nav.parquet")
    stocks = pd.read_parquet(path / "positions.parquet", columns=["trade_date", "market_value"])
    weights = (stocks.assign(squared=stocks.market_value**2).groupby("trade_date")[["market_value", "squared"]].sum())
    effective = (weights.market_value**2 / weights.squared.where(weights.squared > 0)).mean()
    fills = pd.read_parquet(path / "fills.parquet", columns=["trade_date", "order_id", "security_id", "side", "notional",
                                                            "filled_shares", "window_market_shares"])
    buys = fills[fills.side.eq("buy")].merge(
        pd.read_parquet(path / "orders.parquet", columns=["order_id", "signal_date"]),
        on="order_id", how="left", validate="one_to_one",
    )
    if not buys.signal_date.lt(buys.trade_date).all():
        raise ValueError("Missing pre-trade signal dates")
    idx = pd.MultiIndex.from_arrays([buys.signal_date, buys.security_id], names=LIQUIDITY.index.names)
    liq = LIQUIDITY.reindex(idx)
    amount, volume, notional = liq.amount_mean_20d.to_numpy(), liq.volume.to_numpy(), buys.notional.to_numpy()
    both = np.isfinite(amount) & (amount > 0)
    p = buys.filled_shares / buys.window_market_shares
    returns = pd.Series(ledger["return"].to_numpy(), index=pd.to_datetime(ledger.trade_date))
    annual = returns.groupby(returns.index.year).apply(lambda r: r.mean() * np.sqrt(252) / r.std())
    periods = returns.groupby(returns.index.year >= 2023).apply(lambda r: r.mean() * np.sqrt(252) / r.std())
    stats = {"phase": phase, "strategy": name, "mean_effective_holdings": effective,
             "p95_holdings": ledger.n_holdings.quantile(.95),
             "buy_weighted_median_adv20": weighted_median(amount, notional),
             "buy_weighted_median_previous_shares": weighted_median(volume, notional),
             "buy_adv60_share": notional[both & (amount >= 60_000_000)].sum() / notional.sum(),
             "adv_coverage": notional[both].sum() / notional.sum(), "buy_participation_p90": p.quantile(.9),
             "mean_sleeve_targets": ledger.get("sleeve_target_names", pd.Series(dtype=float)).mean(),
             "mean_expected_attainment": ledger.get("expected_attainment", pd.Series(dtype=float)).mean(),
             "sharpe_2020_22": float(periods.loc[False]), "sharpe_2023_24": float(periods.loc[True]),
             **{f"sharpe_{year}": v for year, v in annual.items()}}
    return stats, returns


def summarize(cfg, root, workers, phases, config):
    global LIQUIDITY
    LIQUIDITY = daily_liquidity()
    runs = [root / p for p in phases]
    benchmark = ROOT / cfg["execution"]["benchmarks"]
    compare_benchmarks(benchmark, runs, root / "excess.csv")
    relative = pd.read_csv(root / "excess.csv").query("period == 'all'").pivot(index="strategy", columns="benchmark",
                                                                                  values="relative_return").add_prefix("relative_")
    tasks = [(root, p.name, case) for p in runs for case in load_json(p / "manifest.json")["results"]]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pieces = list(pool.map(footprint, tasks))
    footprint_frame = pd.DataFrame([x for x, _ in pieces])
    daily = pd.DataFrame({s["strategy"]: v for s, v in pieces})
    summary = pd.concat([pd.read_csv(p / "summary.csv") for p in runs], ignore_index=True)
    result = summary.merge(footprint_frame, on="strategy", validate="one_to_one").join(relative, on="strategy")
    result["family"] = np.where(result.strategy.str.startswith("rankx_defensive_quality_")
                                | result.strategy.str.startswith("rankx_quality_"), "quality", "boost")
    result.loc[result.strategy.str.startswith("rankx_four_models_defensive_"), "family"] = "four_models"
    references = {k: s["reference"] for k, s in cfg["families"].items()}
    references["four_models"] = "rankx_four_models_defensive_vwap5d__k450_ref"
    result["reference"] = result.family.map(references)
    baseline = result.set_index("strategy")
    for k in ("sharpe", "cagr", "max_drawdown", "mean_holdings", "annual_gross_turnover", "buy_weighted_median_adv20"):
        ref = result.reference.map(baseline[k])
        result[f"delta_{k}"] = result[k] - ref
    for ref in result.reference.unique():
        candidates = result.loc[result.reference.eq(ref), "strategy"]
        a = active_uncertainty(daily[candidates], daily[ref])
        result.loc[result.reference.eq(ref), "active_lower_95_vs_reference"] = candidates.map(a.simultaneous_lower_95)
    s = cfg["selection"]
    result["research_tradeoff"] = (result.sharpe.ge(s["min_sharpe"]) & result.delta_cagr.ge(-s["max_cagr_shortfall"])
        & result.delta_max_drawdown.le(s["max_incremental_drawdown"]) & result.delta_mean_holdings.lt(0)
        & result.delta_annual_gross_turnover.lt(0) & result.delta_buy_weighted_median_adv20.gt(0))
    result.sort_values(["research_tradeoff", "sharpe"], ascending=False).to_csv(root / "comparison.csv", index=False)
    m = {"protocol": cfg["protocol"], "holdout_accessed": False, "replays": len(result),
         "config_sha256": sha256_file(config),
         "research_tradeoffs": int(result.research_tradeoff.sum()),
         "artifacts": {f: sha256_file(root / f) for f in ("comparison.csv", "excess.csv")},
         "evidence": {p.name: sha256_file(p / "manifest.json") for p in runs}}
    scratch = root / "matrix.partial"
    scratch.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    scratch.replace(root / "matrix.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--phase", choices=["hard", "soft", "refine", "capacity", "combination",
                                       "low_floors", "final_band", "final_stress", "summary"], required=True)
    p.add_argument("--extra-replay", action="append", default=[])
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    root = ROOT / cfg["result_root"]
    if a.phase == "summary":
        summarize(cfg, root, a.workers, ["fixed_width", "hard", "soft", *a.extra_replay], a.config)
    else:
        execute(cfg, root, a.phase, a.workers)
