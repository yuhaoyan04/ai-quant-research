"""Consolidate the family tests and show the feasibility of sparse replication."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from build_factor_risk import PROJECT
from study_strategy_families import REFERENCES
from sweep_index_enhancement import DATA, PRIMARY_RISK

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LIBRARY = {"000852": "1000", "000905": "500", "000300": "300"}


def weight_concentration():
    stocks = pd.read_parquet(PRIMARY_RISK / "stock_inputs.parquet", columns=["weight_as_of", "benchmark_weight"])
    broad = pd.read_parquet(DATA / "snapshots.parquet",
                           columns=["index_code", "weight_as_of", "normalized_benchmark_weight"])
    stocks = stocks.assign(index_code="000852")
    broad = broad.rename(columns={"normalized_benchmark_weight": "benchmark_weight"})
    broad = broad.loc[broad["index_code"].isin(["000905", "000300"])]
    record = []
    data = pd.concat([stocks, broad], ignore_index=True)
    for (index, date), rows in data.loc[data["weight_as_of"].ge("2024-01-01")].groupby(["index_code", "weight_as_of"]):
        weights = rows["benchmark_weight"].sort_values(ascending=False).to_numpy()
        if len(weights) != int(LIBRARY[index]) or not np.isclose(weights.sum(), 1):
            continue
        omitted = 1 - weights.cumsum()
        for fraction in (.25, .5, .75, .9, .95):
            held = int(len(weights) * fraction)
            record.append((index, date, held, fraction, omitted[held - 1], omitted[held - 1] <= .05))
    return pd.DataFrame(record, columns=["index", "weight_as_of", "maximum_names_held", "fraction_of_index",
                                         "minimum_active_share", "compatible_with_five_pct"])


def plot_comparison(data, path):
    r = data.query("study == 'families' and window == 'test_recent' and reference == 'F1' and cost_bp == 10")
    r = r.loc[~r["strategy"].isin(["F1", "B0"])]
    order = r.loc[r["index"].eq("000852")].sort_values("net_excess_annual")["strategy"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 10), sharex=True, sharey=True, layout="constrained")
    y = np.arange(len(order))
    for ax, index in zip(axs, LIBRARY, strict=True):
        part = r.loc[r["index"].eq(index)].set_index("strategy").reindex(order)
        mean = 100 * part["net_excess_annual"]
        lo, hi = 100 * part["net_excess_ci_lower"], 100 * part["net_excess_ci_upper"]
        ax.hlines(y, lo, hi, color="#a8b5c7", lw=1.3)
        ax.scatter(mean, y, c=np.where(mean >= 0, "#12756f", "#a04736"), zorder=3, s=20)
        ax.set_yticks(y, [n.replace("_", " ") for n in order], fontsize=9)
        ax.axvline(0, color="#596574", lw=.8)
        ax.set_title(f"CSI {LIBRARY[index]}")
        ax.set_xlabel("Annualized net excess vs F1 (pp)")
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("Risk-matched strategy families · Jan 2025–Nov 2026 · 10 bp per side", fontsize=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def collect(root):
    results = []
    for index, tag in LIBRARY.items():
        for study in ("families", "membership", "adaptive"):
            for fee in (10, 20):
                data = pd.read_csv(root / f"csi{tag}-{study}-v1" / f"cost-{fee}/metrics.csv")
                results.append(data.assign(index=index, study=study, cost_bp=fee))
    for study in ("satellite", "sparse"):
        for fee in (10, 20):
            data = pd.read_csv(root / f"csi1000-{study}-v1" / f"cost-{fee}/metrics.csv")
            results.append(data.assign(index="000852", study=study, cost_bp=fee))
    data = pd.read_csv(root / "csi1000-execution-methods-v1/metrics.csv")
    results.append(data.assign(index="000852", study="execution"))
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=PROJECT / "analysis")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = collect(args.analysis_root)
    if not set(data["index"]).issubset(REFERENCES):
        raise ValueError("Unexpected index in consolidated outputs")
    data.to_csv(args.output / "strategy_metrics.csv", index=False)
    weight_concentration().to_csv(args.output / "sparse_replication_bounds.csv", index=False)
    plot_comparison(data, args.output / "paired_family_comparison.png")


if __name__ == "__main__":
    main()
