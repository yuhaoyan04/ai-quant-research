"""Attribute the sealed 2020–2024 close1d replay without changing its orders."""

from pathlib import Path

import numpy as np
import pandas as pd

from stage_close1d_research_replay import DATA, END, OUTPUT as MARKET, START, load_json
from run_close1d_research_replay import OUTPUT as REPLAY


INPUTS = DATA / "a_share_close1d_research_inputs_v1"
OUTPUT = DATA / "a_share_close1d_replay_diagnostics_v1.csv"
KEY = ["signal_date", "security_id"]


def read(path: Path, columns=None) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=columns)
    for column in ("trade_date", "signal_date", "entry_date", "exit1d_date", "label1d_known_date"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
            if not frame[column].between(str(START), str(END)).all():
                raise ValueError(f"Unexpected dates in {path}: {column}")
    return frame


def read_targets(days: pd.DatetimeIndex) -> pd.DataFrame:
    path = INPUTS / "targets"
    # The last three research signals do not have labels usable before the seal.
    columns = ["trade_date", "security_id", "entry_date", "exit1d_date", "label1d_known_date", "close1d"]
    frames = [pd.read_parquet(path / f"year={year}/data.parquet", columns=columns,
                              filters=[("trade_date", "<=", days[-4].date())])
              for year in range(START.year, END.year + 1)]
    labels = pd.concat(frames, ignore_index=True).rename(columns={"trade_date": "signal_date"})
    dates = ["signal_date", "entry_date", "exit1d_date", "label1d_known_date"]
    for i, name in enumerate(dates):
        labels[name] = pd.to_datetime(labels[name])
        timeline = dict(zip(days[:-3], days[i:i + len(days) - 3], strict=True))
        if not labels[name].eq(labels["signal_date"].map(timeline)).all():
            raise ValueError(f"Misaligned research labels: {name}")
    if labels.duplicated(KEY).any():
        raise ValueError("Multiple labels for a single signal")
    return labels


def stats(prefix: str, values: pd.Series) -> dict:
    nav = np.r_[1., np.cumprod(1 + values.to_numpy())]
    return {f"{prefix}_bp": 10_000 * values.mean(),
            f"{prefix}_sharpe": np.sqrt(252) * values.mean() / values.std(ddof=1),
            f"{prefix}_drawdown": 1 - (nav / np.maximum.accumulate(nav)).min()}


def buy_order_labels(destination: Path, top: pd.DataFrame) -> dict:
    columns = ["trade_date", "security_id", "side", "reference_price", "filled_shares", "remaining_shares"]
    orders = read(destination / "orders.parquet", columns)
    buys = orders.loc[orders.side.eq("buy")].merge(
        top[["trade_date", "security_id", "close1d"]], on=["trade_date", "security_id"],
        how="left", validate="one_to_one", indicator=True)
    if not buys["_merge"].eq("both").all():
        raise ValueError(f"Buy order outside the verified Top 100: {destination}")
    valid = buys.dropna(subset=["close1d"])
    weights = valid[["filled_shares", "remaining_shares"]].mul(valid.reference_price, axis=0)
    # Within each session use the same cutoff-price weights on filled and missed quantities.
    denom = weights.groupby(valid.trade_date).sum().replace(0, np.nan)
    numerator = weights.mul(valid.close1d, axis=0).groupby(valid.trade_date).sum()
    bp = 10_000 * (numerator / denom).dropna().mean()
    return {"buy_filled_label_bp": bp["filled_shares"], "buy_missed_label_bp": bp["remaining_shares"]}


def diagnose(strategy: str, frame: pd.DataFrame, universe_decile_count: pd.Series,
             exit_dates: pd.DatetimeIndex, universe: pd.Series) -> dict:
    g = frame.groupby("signal_date", sort=False)
    rank = g.cumcount().add(1)
    decile_count = frame.signal_date.map(universe_decile_count)
    if decile_count.isna().any() or not g.size().reindex(universe_decile_count.index).ge(universe_decile_count).all():
        raise ValueError(f"Insufficient staged ranks for {strategy}")
    top = frame.loc[rank <= 100]
    decile = frame.loc[rank <= decile_count]
    top_daily = top.groupby("exit1d_date").close1d
    decile_daily = decile.groupby("exit1d_date").close1d.mean().reindex(exit_dates)
    gross_target = top_daily.mean().reindex(exit_dates)
    if not (top_daily.size() == 100).all() or gross_target.isna().any() or decile_daily.isna().any():
        raise ValueError(f"Incomplete targets for {strategy}")

    destination = REPLAY / strategy
    nav = read(destination / "nav.parquet").set_index("trade_date")
    positions = read(destination / "positions.parquet", ["trade_date", "security_id", "weight"])
    target_keys = top[["trade_date", "security_id"]]
    inside = positions.merge(target_keys, on=["trade_date", "security_id"], how="inner", validate="one_to_one")
    by_day = inside.groupby("trade_date").weight.sum().reindex(nav.index, fill_value=0)
    signal_sessions = nav.index.isin(target_keys.trade_date)
    invested = 1 - nav.cash / nav.nav
    ideal_names = top.sort_values("trade_date").groupby("trade_date").security_id.agg(set).tolist()

    # Put back fees and execution price differences on the original inventory and denominator.
    daily_fees = nav.fees / nav.nav.shift(fill_value=10_000_000)
    daily_slippage = nav.modeled_slippage / nav.nav.shift(fill_value=10_000_000)
    pnl_vwap = nav["return"] + daily_fees + daily_slippage
    result = {"strategy": strategy, "days": len(exit_dates),
              "label_coverage": top.close1d.notna().mean(),
              "top100_missing_zero_bp": 10_000 * (top_daily.sum() / 100).mean(),
              "top100_excess_bp": 10_000 * (gross_target - universe).mean(),
              "target_names_kept": np.mean([len(a & b) for a, b in zip(ideal_names[:-1], ideal_names[1:], strict=True)]),
              "target_weight_in_actual_nav": by_day[signal_sessions].mean(),
              "off_target_weight_in_actual_nav": (invested - by_day)[signal_sessions].mean(),
              "fees_bp": 10_000 * daily_fees.loc[exit_dates].mean(),
              "slippage_bp": 10_000 * daily_slippage.loc[exit_dates].mean()}
    return {**result, **buy_order_labels(destination, top),
            **stats("top100", gross_target), **stats("top_decile", decile_daily),
            **stats("same_book_vwap", pnl_vwap.loc[exit_dates]),
            **stats("net", nav.loc[exit_dates, "return"])}


def main() -> None:
    marks, simulation = load_json(MARKET / "manifest.json"), load_json(REPLAY / "manifest.json")
    if marks["holdout_accessed"] or simulation["holdout_accessed"]:
        raise ValueError("Expected sealed inputs")
    days = pd.DatetimeIndex(marks["sessions"])
    exits = days[2:-1]
    labels = read_targets(days)
    market = read(MARKET / "market.parquet", ["trade_date", "security_id", "is_st", "prefix_zero"])
    st = market.loc[market.is_st.eq(1), ["trade_date", "security_id"]].rename(columns={"trade_date": "signal_date"})
    zero = market.loc[market.prefix_zero.eq(True), ["trade_date", "security_id"]].rename(columns={"trade_date": "entry_date"})
    eligible = labels.merge(st, on=KEY, how="left_anti", validate="one_to_one").merge(
        zero, on=["entry_date", "security_id"], how="left_anti", validate="one_to_one")
    decile_count = np.ceil(eligible.groupby("signal_date").size() / 10).astype(int)
    universe = eligible.groupby("exit1d_date").close1d.mean().reindex(exits)
    if universe.isna().any():
        raise ValueError("Incomplete research benchmark")
    ranks = read(MARKET / "targets.parquet", ["strategy", "trade_date", *KEY])
    results = []
    for strategy, frame in ranks.groupby("strategy", sort=False):
        # Stage order is score descending with stable security-ID ties.
        frame = frame.merge(eligible[[*KEY, "entry_date", "exit1d_date", "close1d"]],
                            on=KEY, how="inner", validate="one_to_one")
        if not frame.trade_date.eq(frame.entry_date).all():
            raise ValueError(f"Target entry does not match replay: {strategy}")
        results.append(diagnose(strategy, frame, decile_count, exits, universe))
    if len(results) != 12:
        raise ValueError("Expected all 12 candidates")
    pd.DataFrame(results).to_csv(OUTPUT, index=False)
    print("Eligible equal-weight benchmark", stats("benchmark", universe), flush=True)
    print(pd.DataFrame(results).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
