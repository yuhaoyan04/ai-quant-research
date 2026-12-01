"""Export the archived CSI 1000 daily benchmark and month-end weights."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
CODE = "000852"


def daily_benchmark(archive, replay_path):
    official = pd.read_csv(archive / "index_daily.csv", dtype={"index_code": str})
    daily = official.loc[official["index_code"].eq(CODE), ["trade_date", "price_close", "total_return_close"]]
    daily = daily.sort_values("trade_date").set_index("trade_date", verify_integrity=True)
    for basis, close in (("price", "price_close"), ("total", "total_return_close")):
        daily[f"official_{basis}_return"] = daily[close].pct_change(fill_method=None)
        daily[f"official_{basis}_nav"] = 100 * daily[close] / daily[close].iloc[0]

    replay = pd.read_csv(replay_path).loc[lambda rows: rows["variant"].eq("review_events")]
    replay = replay.sort_values("trade_date").set_index("trade_date", verify_integrity=True)
    if not replay.index.isin(daily.index).all():
        raise ValueError("Replay dates must be covered by the official index archive")
    anchor = replay.index[0]
    for basis in ("price", "total"):
        daily[f"replay_{basis}_return"] = replay[f"{basis}_return"]
        scale = daily.at[anchor, f"official_{basis}_nav"] / replay.at[anchor, f"{basis}_nav"]
        daily[f"replay_{basis}_nav"] = scale * replay[f"{basis}_nav"]
    return daily


def month_end_weights(archive):
    calendar = pd.read_csv(archive / "rebalance_calendar.csv", dtype={"index_code": str})
    calendar = calendar.loc[calendar["index_code"].eq(CODE), [
        "signal_date", "execution_date", "complete_weight_snapshot",
        "weight_publication_before_execution_verified", "execution_membership_verified",
    ]].rename(columns={"signal_date": "weight_as_of", "execution_date": "next_session"})
    weights = pd.read_parquet(archive / "complete_weight_snapshots.parquet", filters=[("index_code", "=", CODE)],
                              columns=["weight_as_of", "instrument_id", "normalized_benchmark_weight", "source"])
    weights = weights.rename(columns={"normalized_benchmark_weight": "benchmark_weight"})
    weights = calendar.merge(weights, on="weight_as_of", how="left", validate="one_to_many")
    complete = weights.loc[weights["complete_weight_snapshot"]]
    summary = complete.groupby("weight_as_of")["benchmark_weight"].agg(["size", "sum", "min"])
    if (complete["instrument_id"].isna().any()
            or complete["benchmark_weight"].isna().any()
            or complete.duplicated(["weight_as_of", "instrument_id"]).any()
            or not (summary["size"].eq(1000) & summary["sum"].sub(1).abs().lt(1e-9) & summary["min"].gt(0)).all()):
        raise ValueError("Invalid complete CSI 1000 weight snapshot")
    return weights.sort_values(["weight_as_of", "instrument_id"], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "data/inception/20261125")
    parser.add_argument("--replay", type=Path,
                        default=PROJECT.parent / "Index-Build/reports/csi1000_history_verified/daily.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    daily = daily_benchmark(args.archive, args.replay)
    weights = month_end_weights(args.archive)
    args.output.mkdir(parents=True)
    daily.to_csv(args.output / "daily_benchmark.csv")
    weights.to_parquet(args.output / "month_end_weights.parquet", index=False)


if __name__ == "__main__":
    main()
