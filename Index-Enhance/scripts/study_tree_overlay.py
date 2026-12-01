"""Compare a frozen tree overlay and a trading buffer with the simple F1 tilt."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from build_factor_risk import PROJECT, TRADING_YEAR
from research_csi1000_optimizer import ranked
from sweep_index_enhancement import MAX_SHARE, SIGNALS, benchmark, load_market, research_replay, signal_rows


VALIDATION_START = "2021-01-01"
CATALOG = {
    "B0": (None, "linear"),
    "F1": ("mix", "original"),
    "F1_buffer": ("mix", "buffered_f1"),
    "tree": ("tree", "linear"),
    "F1_tree_blend": ("blend", "linear"),
    "F1_tree_buffer": ("blend", "buffered_linear"),
}
MODEL_PARAMS = {
    "max_iter": 80,
    "learning_rate": .05,
    "max_leaf_nodes": 7,
    "min_samples_leaf": 100,
    "l2_regularization": 1,
    "early_stopping": False,
    "random_state": 813,
}


def fit_tree(labels):
    features, targets, ends = [], [], []
    for _, end, x, y in labels:
        valid = np.isfinite(y)
        if valid.sum() >= 500:
            features.append(x[valid])
            targets.append(ranked(pd.Series(y[valid])))
            ends.append(end)
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(np.concatenate(features), np.concatenate(targets))
    return model, len(ends), max(ends)


def tree_scores(x, industry, beta, model):
    names = list(SIGNALS)
    mix = x[:, [names.index(k) for k in ("earnings", "quality", "momentum")]].mean(axis=1)
    tree = ranked(pd.Series(model.predict(x)))
    return {"mix": mix, "tree": tree, "blend": (ranked(pd.Series(mix)) + tree) / 2}


def validation_scores(daily):
    early = daily.loc[daily["trade_date"].lt("2022-01-01")]
    paired = early.pivot(index="trade_date", columns="strategy", values="net_return")
    excess = paired.drop(columns=["B0", "F1"]).sub(paired["F1"], axis=0)
    return (excess.mean() / excess.std() * np.sqrt(TRADING_YEAR)).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transfer", choices=["000905", "000300"], help="Transfer the unmodified tree score and allocator")
    parser.add_argument("--tree-only", action="store_true", help="Replay the tree alongside B0 and F1 at both fee levels")
    parser.add_argument("--match-f1-risk", action="store_true", help="Scale the tree active tilt down to the F1 risk forecast")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cfg = json.loads((PROJECT / "config/research-v1.json").read_text())
    stocks, cov, names, ref = benchmark("000852")
    features, prices, sessions = load_market(stocks, replay_start=VALIDATION_START)
    records, labels = signal_rows(stocks, features, prices, sessions, cov, names, sample_until=VALIDATION_START)
    model, count, last = fit_tree(labels)
    champion = "tree" if args.transfer or args.tree_only or args.match_f1_risk else None
    catalog = dict(CATALOG)
    if args.match_f1_risk:
        champion = "tree_risk_matched"
        catalog[champion] = ("tree", "match_f1_risk")
    index = args.transfer or "000852"
    replay_start = VALIDATION_START
    if args.transfer:
        del features, prices, records, labels
        replay_start = "2024-01-01"
        stocks, cov, names, ref = benchmark(index)
        features, prices, sessions = load_market(stocks, replay_start=replay_start)
        records, _ = signal_rows(stocks, features, prices, sessions, cov, names, sample_until=replay_start)
    if champion is not None:
        (args.output / "selection.json").write_text(json.dumps({
            "fixed_candidate": champion,
            "index": index,
            "training_index": "000852",
            "n_training_months": count,
            "last_training_label_date": last,
            "model": MODEL_PARAMS,
            "active_share_limit": MAX_SHARE,
        }, indent=2) + "\n")
    for fee in (10, 20):
        group = list(catalog) if champion is None else ["B0", "F1", champion]
        daily, audit, weights = research_replay(
            records, prices, sessions, ref, cfg, group, model, fee,
            catalog=catalog, replay_start=replay_start, score_builder=tree_scores,
        )
        if champion is None:
            ir = validation_scores(daily)
            champion = ir.idxmax()
            (args.output / "selection.json").write_text(json.dumps({
                "selected_on_2021": champion,
                "validation_information_ratio_vs_F1": ir.to_dict(),
                "n_training_months": count,
                "last_training_label_date": last,
                "training_label_horizon": 20,
                "features": list(SIGNALS),
                "model": MODEL_PARAMS,
                "minimum_weight_change": .0005,
                "active_share_limit": MAX_SHARE,
            }, indent=2) + "\n")
        out = args.output / f"cost-{fee}"
        out.mkdir()
        daily.to_csv(out / "daily.csv", index=False)
        audit.to_csv(out / "rebalance.csv", index=False)
        weights.to_parquet(out / "weights.parquet", index=False)
        print(f"{fee} bp: frozen candidate {champion}", flush=True)


if __name__ == "__main__":
    main()
