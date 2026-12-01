"""Compare the net rolling portfolios with index total-return histories."""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.experiment_registry import sha256_file


def compare(nav: pd.DataFrame, benchmark: pd.Series) -> list[dict]:
    actual = nav.set_index(pd.to_datetime(nav.trade_date))["return"]
    if actual.index.has_duplicates or not actual.index.is_monotonic_increasing or not actual.index.isin(benchmark.index).all():
        raise ValueError("Strategy and benchmark sessions must align without gaps")
    b = benchmark.loc[actual.index]
    if actual.isna().any() or b.isna().any():
        raise ValueError("Missing strategy or benchmark return")
    data = []
    for name, series in [("all", actual), *[(str(y), g) for y, g in actual.groupby(actual.index.year)]]:
        base = b.loc[series.index]
        active = series - base
        stdev = active.std(ddof=1)
        wealth = (1 + series).prod()
        index_wealth = (1 + base).prod()
        relative = wealth / index_wealth
        annual = 365.25 / (series.index[-1] - series.index[0]).days if name == "all" else 1
        data.append({"period": name, "sessions": len(series), "strategy_return": wealth**annual - 1,
                     "benchmark_return": index_wealth**annual - 1, "relative_return": relative**annual - 1,
                     "information_ratio": np.sqrt(252) * active.mean() / stdev if stdev > 0 else np.nan})
    return data


def run(benchmarks: Path, replays: list[Path], output: Path) -> None:
    frame = pd.read_parquet(benchmarks)
    frame = frame[frame.return_type.eq("total_return")].copy()
    frame["trade_date"] = pd.to_datetime(frame.tradeDate, format="%Y%m%d")
    if frame.trade_date.max().date() >= date(2025, 1, 1):
        raise ValueError("Benchmark input crosses the research boundary")
    levels = frame.pivot(index="trade_date", columns="benchmark", values="close").sort_index().astype(float)
    if (levels <= 0).any().any() or set(levels) != {"CSI500", "CSI1000"}:
        raise ValueError("Expected both official total-return benchmarks")
    returns = levels.pct_change(fill_method=None)
    results = []
    for root in replays:
        receipt = json.loads((root / "manifest.json").read_text())
        if receipt["holdout_accessed"] or receipt["last_mark"] >= "2025-01-01":
            raise ValueError("Expected a sealed research replay")
        for case in receipt["results"]:
            relative = f"{case}/nav.parquet"
            path = root / relative
            if sha256_file(path) != receipt["files"][relative]:
                raise ValueError(f"Changed portfolio ledger for {case}")
            nav = pd.read_parquet(path, columns=["trade_date", "return"])
            for benchmark in returns:
                for row in compare(nav, returns[benchmark]):
                    results.append({"strategy": case, "replay_group": root.parent.name, "phase": root.name, "benchmark": benchmark, **row})
    pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--replay", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.benchmarks, args.replay, args.output)
