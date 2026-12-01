"""Evaluate sparse index sampling with proportional and signal-weighted redistribution."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT
from study_strategy_families import EARLY, RECENT, summarize
from sweep_index_enhancement import MAX_SHARE, benchmark, load_market, research_replay, signal_rows


RULES = {"sample90": (.90, False), "sample95": (.95, False), "sample90_scored": (.90, True)}
CATALOG = {"B0": (None, "linear"), "F1": ("F1", "prepared_fixed"),
           **{name: (name, "prepared_fixed") for name in RULES}}


def allocate(seed, priority, ceiling, budget):
    """Distribute a weight budget to positive-priority stocks subject to position limits."""
    target = seed.copy()
    while budget > 1e-12:
        room = np.maximum(ceiling - target, 0)
        valid = (room > 1e-12) & (priority > 0)
        if not valid.any():
            break
        share = priority[valid] / priority[valid].sum()
        take = np.minimum(room[valid], share * budget)
        target[valid] += take
        budget -= take.sum()
    return target, budget


def sampled(b, industry, score, fraction, is_scored):
    count = int(len(b) * fraction)
    retained = np.zeros(len(b), dtype=bool)
    retained[np.argsort(-b, kind="stable")[:count]] = True
    share = b[~retained].sum()
    if share > MAX_SHARE:
        return b, False
    cap = np.minimum(np.maximum(.01, b), b + .005)
    group = industry.argmax(axis=1)
    weights = np.where(retained, b, 0)
    intensity = weights * np.exp(score) if is_scored else weights
    carry = 0.
    for group_id in np.unique(group):
        mask = group == group_id
        weights[mask], left = allocate(weights[mask], intensity[mask], cap[mask], b[mask & ~retained].sum())
        carry += left
    weights, left = allocate(weights, intensity, cap, carry)
    if left > 1e-10 or not np.isclose(weights.sum(), 1, atol=1e-9, rtol=0):
        raise ValueError("Sparse sample cannot allocate the remaining benchmark weight")
    return weights, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-study", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cfg = json.loads((PROJECT / "config/research-v1.json").read_text())
    control = pd.read_parquet(args.control_study / "cost-10/weights.parquet", filters=[("strategy", "=", "F1")])
    prior_f1 = {d: group.set_index("security_id")["target_weight"] for d, group in control.groupby("trade_date")}
    start = min(prior_f1)
    roster, cov, names, official = benchmark("000852")
    roster = roster.loc[roster["risk_date"].ge(start)]
    f, p, cal = load_market(roster, replay_start=start)
    records, _ = signal_rows(roster, f, p, cal, cov, names, sample_until=start)
    aims, flags = {}, []
    for date, _, rows, x, industry, _, _, _, _ in records:
        b = rows["benchmark_weight"].to_numpy()
        scores = x[:, [0, 2, 4]].mean(axis=1)
        aims[date] = {"F1": prior_f1[date].reindex(rows.index).to_numpy() - b}
        for strategy, (fraction, blend) in RULES.items():
            weights, feasible = sampled(b, industry, scores, fraction, blend)
            aims[date][strategy] = weights - b
            flags.append((date, strategy, np.count_nonzero(weights > 0), feasible))
    pd.DataFrame(flags, columns=["trade_date", "strategy", "target_positive_positions", "feasible"]).to_csv(
        args.output / "target_counts.csv", index=False)
    for fee in (10, 20):
        result, audit, weights = research_replay(
            records, p, cal, official, cfg, CATALOG, None, fee, catalog=CATALOG, replay_start=start,
            score_builder=lambda *args: {}, prepared_active=aims,
        )
        windows = {"test_early": EARLY, "test_recent": RECENT}
        metrics = pd.concat([summarize(result, "H00852", *window, key) for key, window in windows.items()], ignore_index=True)
        out = args.output / f"cost-{fee}"
        out.mkdir()
        result.to_csv(out / "daily.csv", index=False)
        audit.to_csv(out / "rebalance.csv", index=False)
        weights.to_parquet(out / "weights.parquet", index=False)
        metrics.to_csv(out / "metrics.csv", index=False)
        print(fee, flush=True)


if __name__ == "__main__":
    main()
