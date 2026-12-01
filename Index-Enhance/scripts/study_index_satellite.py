"""Test ex-index sleeves and a lagged index membership event proxy."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT
from enhancement_families import active_weights, exposures_capped
from study_strategy_families import EARLY, RECENT, REFERENCES, summarize
from sweep_index_enhancement import benchmark, load_market, research_replay, signal_rows


CATALOG = {
    "B0": (None, "linear"), "F1": ("F1", "prepared_fixed"),
    "external_value": ("external_value", "prepared_match_f1"),
    "external_trend": ("external_trend", "prepared_match_f1"),
    "external_f1_blend": ("external_f1_blend", "prepared_match_f1"),
    "lagged_membership": ("lagged_membership", "prepared_match_f1"),
}


def satellite(b, scores, groups, eligible):
    active = np.zeros(len(b))
    for group in np.unique(groups[eligible]):
        funds = (groups == group) & (b > 0)
        choices = np.flatnonzero((groups == group) & eligible)
        if not len(choices) or b[funds].sum() < .01:
            continue
        best = choices[np.argsort(-scores[choices], kind="stable")[:max(1, len(choices) // 5)]]
        amount = min(.02 * b[funds].sum(), .005 * len(best))
        active[best] = amount / len(best)
        active[funds] = -amount * b[funds] / b[funds].sum()
    return active


def prepared(records, prior_f1):
    book = {}
    prev = older = None
    for day, _, rows, x, industry, beta, adv, _, _ in records:
        b = rows["benchmark_weight"].to_numpy()
        groups = industry.argmax(axis=1)
        recent = prev.difference(older) if older is not None else set()
        older, prev = prev, set(rows.index[b > 0])
        if day not in prior_f1:
            continue
        investable = (b == 0) & (adv >= 10_000_000)
        fixed = prior_f1[day].reindex(rows.index).fillna(0).to_numpy() - b
        value = satellite(b, x[:, :4].mean(axis=1), groups, investable)
        trend = satellite(b, (x[:, 4] + x[:, 5]) / 2, groups, investable)
        membership = rows.index.isin(recent).astype(float) * (b > 0)
        additions = active_weights(membership, b, groups)
        book[day] = {"F1": fixed, "external_value": value, "external_trend": trend,
                     "external_f1_blend": .5 * fixed + .5 * value, "lagged_membership": additions}
        for name in list(book[day])[1:]:
            book[day][name] = exposures_capped(book[day][name], industry, beta)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-study", type=Path, required=True)
    parser.add_argument("--index", choices=list(REFERENCES), default="000852")
    parser.add_argument("--membership-only", action="store_true")
    args = parser.parse_args()
    if not args.membership_only and args.index != "000852":
        parser.error("The satellite's parent index is CSI 1000")
    args.output.mkdir(parents=True)
    cfg = json.loads((PROJECT / "config/research-v1.json").read_text())
    weights = pd.read_parquet(args.control_study / "cost-10/weights.parquet", filters=[("strategy", "=", "F1")])
    prior_f1 = {d: group.set_index("security_id")["target_weight"] for d, group in weights.groupby("trade_date")}
    main_book, cov, names, official = benchmark(args.index)
    if args.membership_only:
        start = min(prior_f1)
        roster = main_book.loc[main_book["risk_date"].ge(f"{int(start[:4]) - 1}-10-01")]
        catalog = {name: CATALOG[name] for name in ("B0", "F1", "lagged_membership")}
    else:
        external, _, _, _ = benchmark("000905")
        dates = sorted(set(main_book["risk_date"]) & set(external["risk_date"]) & prior_f1.keys())
        start = dates[0]
        existing = main_book.loc[main_book["risk_date"].isin(dates)]
        extended = external.loc[external["risk_date"].isin(dates)].assign(benchmark_weight=0.)
        roster = pd.concat([existing, extended], ignore_index=True).drop_duplicates(["risk_date", "security_id"])
        catalog = CATALOG
    f, p, cal = load_market(roster, replay_start=start)
    records, _ = signal_rows(roster, f, p, cal, cov, names, sample_until=roster["risk_date"].min())
    targets = prepared(records, prior_f1)
    for fee in (10, 20):
        daily, audit, weights = research_replay(
            records, p, cal, official, cfg, catalog, None, fee, catalog=catalog, replay_start=start,
            score_builder=lambda *args: {}, prepared_active=targets,
        )
        windows = {"test_recent": RECENT}
        if args.membership_only and args.index == "000852":
            windows["test_early"] = EARLY
        m = pd.concat([summarize(daily, REFERENCES[args.index], *window, label) for label, window in windows.items()],
                      ignore_index=True)
        out = args.output / f"cost-{fee}"
        out.mkdir()
        daily.to_csv(out / "daily.csv", index=False)
        audit.to_csv(out / "rebalance.csv", index=False)
        weights.to_parquet(out / "weights.parquet", index=False)
        m.to_csv(out / "metrics.csv", index=False)
        print(fee, flush=True)


if __name__ == "__main__":
    main()
