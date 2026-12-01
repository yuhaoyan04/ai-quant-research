"""Reconcile constituent returns from archived weights against the official total-return index."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd

from check_historical_inputs import DAILY_SOURCE, INCEPTION, audit_prices, file_hash, input_data, maintenance_scope, required_prices

from index_paths import REPLICATION

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter


NO_TRADE = {"reported_no_trade", "documented_suspension"}
VERIFIED = {"verified_proportional_price", "legacy_proportional_link_verified"}
PRICE_COLUMNS = [
    "index_code", "weight_as_of", "trade_date", "instrument_id",
    "qfq_return_1d", "price_audit_status", "early_crosschecked_return", "close", "pre_close",
]
RETURN_COLUMNS = PRICE_COLUMNS[4:]
DIAGNOSTIC_COLUMNS = [
    "index_code", "trade_date", "weight_as_of", "instrument_id",
    "price_audit_status", "weight_before_return",
]
CAPITAL_DIR = REPLICATION / "data" / "benchmark_v1"


def correct_observed_weights(inception: Path, weights: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    folder = inception / "source" / "reconciliation"
    receipt = folder / "historical_corrections.json"
    if not receipt.is_file():
        return weights, {}
    spec = json.loads(receipt.read_bytes())
    listing = {}
    corrected = weights.copy()
    for day, event in spec["weight_corrections"].items():
        for filename in event["evidence"]:
            if file_hash(folder / filename) != spec["evidence"][filename]["sha256"]:
                raise ValueError(f"The index or listing announcement changed: {filename}")
        source = inception / event["source_path"]
        if file_hash(source) != event["source_sha256"]:
            raise ValueError(f"The alternative source changed: {source}")
        data = pd.read_parquet(source, columns=["EndDate", "SecuCode", "weight_raw"])
        data = data.loc[data["EndDate"].astype(str).eq(day)].copy()
        current = corrected["index_code"].eq(event["index_code"]) & corrected["weight_as_of"].eq(day)
        data["instrument_id"] = data["SecuCode"].str[0].map({"6": "sh.", "0": "sz.", "3": "sz."}) + data["SecuCode"]
        for code, historical in event["archive_securities"].items():
            data.loc[data["SecuCode"].eq(code), "instrument_id"] = historical
        data = data.set_index("instrument_id", verify_integrity=True)
        current_ids = corrected.loc[current, "instrument_id"]
        previous = corrected.loc[corrected["index_code"].eq(event["index_code"]) & corrected["weight_as_of"].lt(day)]
        previous_ids = set(previous.loc[previous["weight_as_of"].eq(previous["weight_as_of"].max()), "instrument_id"])
        confirmed = (previous_ids - set(event["removed"])) | set(event["added"])
        raw = data["weight_raw"]
        if (set(data.index) != set(current_ids) or set(data.index) != confirmed
                or not raw.gt(0).all() or abs(raw.sum() - 1) > .005):
            raise ValueError(f"The replacement weight source fails its published membership checks on {day}")
        corrected.loc[current, "normalized_benchmark_weight"] = current_ids.map(raw / raw.sum())
        corrected.loc[current, "weight_pct"] = current_ids.map(raw * 100)
        corrected.loc[current, "snapshot_weight_sum_pct"] = raw.sum() * 100
        corrected.loc[current, "source_path"] = event["source_path"]
        corrected.loc[current, "source"] = "Juyuan close snapshot reconciled with index notice"
        for member, reference in event["listing_reference"].items():
            listing[(event["index_code"], day, member)] = reference
    return corrected, listing


def capital_events(archive: Path) -> dict[str, pd.DataFrame]:
    archive_hash = file_hash(archive / "gbbq.zip")
    table = archive / f"gbbq-{archive_hash[:16]}.parquet"
    records = pd.read_parquet(table, filters=[("category", "==", 1)]).drop_duplicates()
    records["trade_date"] = pd.to_datetime(records["datetime"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    records["instrument_id"] = records["market"].map({0: "sz.", 1: "sh."}) + records["code"]
    records["cash"] = records["hongli_panqianliutong"] / 10
    records["bonus"] = records["songgu_qianzongguben"] / 10
    records["rights"] = records["peigu_houzongguben"] / 10
    records["rights_proceeds"] = records["rights"] * records["peigujia_qianzongguben"]
    fields = ["cash", "bonus", "rights", "rights_proceeds"]
    records = records.loc[records[fields].ge(0).all(axis=1) & records[["cash", "bonus", "rights"]].gt(0).any(axis=1)]
    daily = records.groupby(["trade_date", "instrument_id"], sort=False)[fields].sum()
    return {day: rows.droplevel("trade_date") for day, rows in daily.groupby(level="trade_date", sort=False)}


def opening_base(window: pd.DataFrame | None, prior_close: pd.Series | None, events: pd.DataFrame | None,
                 members: pd.Index) -> pd.Series:
    factor = pd.Series(1.0, index=members)
    if events is None or prior_close is None or window is None:
        return factor
    current = events.reindex(members)
    reference = window["pre_close"].reindex(members).astype(float)
    previous = prior_close.reindex(members)
    shares = 1 + current["bonus"] + current["rights"]
    expected = (previous - current["cash"] + current["rights_proceeds"]) / shares
    tolerance = np.where((current["cash"] > 0) & (shares == 1), np.maximum(.011, current["cash"] * .02), .011)
    validated = (previous.gt(0) & reference.gt(0) & (reference - expected).abs().le(tolerance))
    factor.loc[validated] = (shares * reference / previous).loc[validated]
    return factor


def observed_schedule(weights: pd.DataFrame, sessions: pd.Series, index: pd.DataFrame) -> pd.DataFrame:
    dates = weights[["index_code", "weight_as_of"]].drop_duplicates().rename(columns={"weight_as_of": "signal_date"})
    limits = index.groupby("index_code")["trade_date"].agg(first_day="min", last_day="max")
    dates = dates.join(limits, on="index_code")
    dates = dates.loc[dates["signal_date"].gt(dates["first_day"])
                      & dates["signal_date"].le(dates["last_day"])].copy()
    next_day = pd.Series(sessions.shift(-1).to_numpy(), index=sessions)
    dates["execution_date"] = dates["signal_date"].map(next_day).fillna(dates["signal_date"])
    dates["complete_weight_snapshot"] = True
    return dates.sort_values(["index_code", "signal_date"])


def constituent_returns(window: pd.DataFrame | None, members: pd.Index) -> tuple[pd.Series, pd.Series, pd.Series]:
    rows = pd.DataFrame(index=members, columns=RETURN_COLUMNS) if window is None else window.reindex(members)
    mark = rows["price_audit_status"].fillna("price_missing")
    returns = rows["qfq_return_1d"].astype(float).where(mark.isin(VERIFIED))
    crosschecked = rows["early_crosschecked_return"].astype(float)
    secondary = returns.isna() & crosschecked.notna() & ~mark.isin(NO_TRADE)
    returns.loc[secondary] = crosschecked.loc[secondary]
    returns.loc[mark.isin(NO_TRADE)] = 0.0
    return returns, mark, secondary


def replicate(index: pd.DataFrame, schedule: pd.DataFrame, weights: pd.DataFrame,
              data: pd.DataFrame, *, reconcile_observed: bool = False,
              actions: dict[str, pd.DataFrame] | None = None,
              reference_change_days: frozenset[str] = frozenset()) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = set(schedule["signal_date"]) | {index["trade_date"].iloc[0]}
    snapshots = {
        day: rows.set_index("instrument_id")["normalized_benchmark_weight"]
        for day, rows in weights.loc[weights["weight_as_of"].isin(dates)].groupby("weight_as_of")
    }
    windows = {
        (anchor, day): rows.set_index("instrument_id")[RETURN_COLUMNS]
        for (anchor, day), rows in data.groupby(["weight_as_of", "trade_date"], sort=False)
    }
    holding = None
    last_close = None
    segment = None
    nav = np.nan
    anchor = None
    rows, diagnostics = [], []
    for day in index.itertuples(index=False):
        portfolio_return = np.nan
        replicated_nav = np.nan
        available_weight = np.nan
        secondary_weight = np.nan
        status = "weight_snapshot_missing" if anchor not in snapshots else "awaiting_new_snapshot"
        held_weight_date = anchor
        output_segment = segment
        basis = None
        action_count = 0
        close_weights = snapshots.get(day.trade_date)
        same_day = (reconcile_observed and bool(rows) and close_weights is not None
                    and (holding is None or day.trade_date in reference_change_days
                         or set(close_weights.index) != set(holding.index)))
        day_weights = close_weights if same_day else holding
        if day_weights is not None:
            if same_day:
                held_weight_date = day.trade_date
            window = windows.get((held_weight_date, day.trade_date))
            returns, mark, use_secondary = constituent_returns(window, day_weights.index)
            valid = np.isfinite(returns) & returns.gt(-1)
            available_weight = float(day_weights.loc[valid].sum() / day_weights.sum())
            if valid.all():
                if same_day:
                    # At a constituent change the closing weights already reflect the effective basket.
                    opening = close_weights / (1 + returns)
                    portfolio_return = float(close_weights.sum() / opening.sum() - 1)
                    day_weights = opening
                    if segment is None:
                        previous = rows[-1]
                        output_segment = segment = previous["trade_date"]
                        nav = previous["official_total_return_nav"]
                        previous["new_segment_anchor_nav"] = nav
                    basis = "same_day_closing_weights"
                else:
                    if actions is not None:
                        factors = opening_base(window, last_close, actions.get(day.trade_date), day_weights.index)
                        day_weights = day_weights * factors
                        action_count = int(factors.ne(1).sum())
                    holding = day_weights * (1 + returns)
                    portfolio_return = float(holding.sum() / day_weights.sum() - 1)
                    basis = "prior_closing_weights"
                if window is not None:
                    marks = window["close"].reindex(day_weights.index).astype(float)
                    last_close = marks.where(marks.gt(0)).combine_first(last_close) if last_close is not None else marks
                secondary_weight = float(day_weights.loc[use_secondary].sum() / day_weights.sum())
                nav *= 1.0 + portfolio_return
                replicated_nav = nav
                status = "replicated"
            else:
                for instrument in day_weights.index[~valid]:
                    diagnostics.append({
                        "index_code": day.index_code, "trade_date": day.trade_date,
                        "weight_as_of": held_weight_date, "instrument_id": instrument,
                        "price_audit_status": mark.loc[instrument],
                        "weight_before_return": (np.nan if same_day else
                                                 float(day_weights.loc[instrument] / day_weights.sum())),
                    })
                status = "unverified_constituent_return"
                holding = None
                segment = None
        if day.trade_date in dates:
            anchor = day.trade_date
            holding = close_weights
            if holding is None:
                segment = None
            elif segment is None:
                segment = anchor
                nav = day.total_return_rebased_100
                if status == "weight_snapshot_missing" or status == "awaiting_new_snapshot":
                    status = "segment_anchor"
            if holding is not None:
                marked = windows.get((anchor, day.trade_date))
                if marked is not None:
                    observed = marked["close"].reindex(holding.index).astype(float)
                    observed = observed.where(observed.gt(0))
                    last_close = (observed.combine_first(last_close.reindex(holding.index))
                                  if last_close is not None else observed)
        rows.append({
            "index_code": day.index_code, "trade_date": day.trade_date,
            "official_total_return_nav": day.total_return_rebased_100,
            "official_total_return": day.total_return_daily_return,
            "replicated_nav": replicated_nav, "replicated_return": portfolio_return,
            "daily_difference_bp": (portfolio_return - day.total_return_daily_return) * 10_000,
            "weight_used_as_of": held_weight_date, "available_weight": available_weight,
            "early_crosschecked_return_weight": secondary_weight,
            "return_weight_basis": basis,
            "constituent_reference_adjustments": action_count,
            "replication_segment": output_segment if status == "replicated" else None,
            "new_segment_anchor_nav": nav if segment == day.trade_date else np.nan,
            "status": status,
        })
    return pd.DataFrame(rows), pd.DataFrame(diagnostics, columns=DIAGNOSTIC_COLUMNS)


def summarize(data: pd.DataFrame) -> dict:
    valid = data.loc[data["status"].eq("replicated")]
    errors = valid["daily_difference_bp"]
    lengths = valid.groupby("replication_segment")["trade_date"].agg(["size", "min", "max"])
    longest = lengths.sort_values("size", ascending=False).iloc[0] if not lengths.empty else None
    return {
        "first_session": data["trade_date"].iloc[0],
        "last_session": data["trade_date"].iloc[-1],
        "expected_returns": int(data["official_total_return"].notna().sum()),
        "replicated_returns": len(valid),
        "plotted_segments": len(lengths),
        "sessions_using_early_crosschecked_returns": int(valid["early_crosschecked_return_weight"].gt(0).sum()),
        "sessions_from_same_day_closing_weights": int(valid["return_weight_basis"].eq("same_day_closing_weights").sum()),
        "sessions_with_constituent_reference_adjustments": int(valid["constituent_reference_adjustments"].gt(0).sum()),
        "mean_absolute_daily_difference_bp": float(errors.abs().mean()) if not errors.empty else None,
        "annualized_tracking_error": float(errors.std() / 10_000 * np.sqrt(252)) if len(errors) > 1 else None,
        "largest_absolute_difference_bp": float(errors.abs().max()) if not errors.empty else None,
        "longest_segment": None if longest is None else {
            "anchor": str(longest.name), "first_return": str(longest["min"]),
            "last_return": str(longest["max"]), "returns": int(longest["size"]),
        },
        "sessions_by_status": {k: int(n) for k, n in data["status"].value_counts().items()},
    }


def visualize(daily: pd.DataFrame, summaries: dict, figure_path: Path, font: Path | None,
              *, monthly: bool = False) -> None:
    if font is not None:
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    chinese = font is not None
    navy, teal, text = "#284766", "#0d937a", "#182d3e"
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), dpi=175,
                                sharex="col", gridspec_kw={"height_ratios": [2.5, 1]})
    figure.subplots_adjust(left=.095, right=.98, bottom=.12, top=.78, wspace=.21, hspace=.13)
    figure.text(.095, .938, "成分股复现净值与官方全收益指数" if chinese else
                "Constituent replication and official total-return indices",
                fontsize=23, color=text, weight="bold")
    subtitle = "按月末收盘权重更新持仓" if monthly else "按实际观测的收盘权重更新持仓"
    english_subtitle = "Month-end closing weights" if monthly else "All observed closing-weight snapshots"
    figure.text(.095, .882, subtitle + "，区间内按个股复权收益漂移" if chinese else
                english_subtitle + ", with holdings drifting by adjusted stock returns",
                fontsize=11, color="#415970")
    for column, (code, panel) in enumerate(daily.groupby("index_code", sort=True)):
        upper, lower = axes[:, column]
        name = {"000300": "沪深300", "000852": "中证1000"}[code] if chinese else (
            {"000300": "CSI 300", "000852": "CSI 1000"}[code])
        summary = summaries[code]
        date_axis = pd.to_datetime(panel["trade_date"])
        upper.plot(date_axis, panel["official_total_return_nav"], color=navy, lw=1.0,
                   label="官方全收益" if chinese else "Official total return")
        by_date = panel.set_index("trade_date")
        for position, (anchor, segment) in enumerate(panel.groupby("replication_segment", sort=True)):
            line = segment.set_index("trade_date")["replicated_nav"]
            line = pd.concat([pd.Series({anchor: by_date.at[anchor, "new_segment_anchor_nav"]}), line])
            upper.plot(pd.to_datetime(line.index), line, color=teal, lw=1.35,
                       label=("成分股复现" if chinese else "Constituent replication") if position == 0 else None)
        count = f'{summary["replicated_returns"]:,} / {summary["expected_returns"]:,}'
        upper.set_title(f"{name}　{count} 个交易日" if chinese else f"{name}    {count} returns",
                        loc="left", color=text, fontsize=12, weight="bold", pad=9)
        upper.set_yscale("log")
        ymin, ymax = upper.get_ylim()
        upper.yaxis.set_major_locator(FixedLocator([y for y in (50, 75, 100, 150, 200, 300, 400, 600, 800, 1200)
                                                    if ymin < y < ymax]))
        upper.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}"))
        upper.yaxis.set_minor_formatter(NullFormatter())
        upper.legend(loc="upper left", frameon=False, fontsize=9)
        lower.scatter(date_axis, panel["daily_difference_bp"], s=2.7, color=teal, alpha=.58, linewidths=0)
        lower.axhline(0, color=navy, alpha=.5, linewidth=.7)
        for axis in (upper, lower):
            axis.spines[["right", "top"]].set_visible(False)
            axis.spines[["bottom", "left"]].set_color("#d3dce5")
            axis.tick_params(labelcolor="#415970", color="#d3dce5", labelsize=9)
            axis.grid(axis="y", color="#e7edf2", linewidth=.65)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylabel("净值（对数坐标）" if chinese else "NAV (log scale)", color=text)
    axes[1, 0].set_ylabel("日收益差（基点）" if chinese else "Daily difference (bp)", color=text)
    figure.text(.095, .045, "绿线中断处缺少可核实输入。每段使用当日官方净值起算，跨缺口的累计收益留空。"
                if chinese else "Segments start at the official NAV. Missing inputs interrupt the replication.",
                color="#415970", fontsize=10)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=175, facecolor="white")
    plt.close(figure)


def read_price_panels(price_directory: Path) -> pd.DataFrame:
    prices = pd.concat(
        [pd.read_parquet(path, columns=PRICE_COLUMNS) for path in sorted(price_directory.glob("prices_*.parquet"))],
        ignore_index=True,
    )
    if prices.duplicated(PRICE_COLUMNS[:4]).any():
        raise ValueError("Daily holdings panel contains duplicate instrument/date keys")
    return prices


def apply_listing_references(prices: pd.DataFrame, listing: dict) -> None:
    for (code, day, member), reference in listing.items():
        valid = (prices["index_code"].eq(code) & prices["weight_as_of"].eq(day)
                 & prices["trade_date"].eq(day) & prices["instrument_id"].eq(member))
        row = prices.loc[valid]
        if (len(row) != 1 or not np.isclose(row["pre_close"].iat[0], reference, rtol=0, atol=1e-9)
                or not row["close"].gt(0).all()):
            raise ValueError(f"The documented listing reference disagrees with the local quote on {day}")
        prices.loc[valid, "qfq_return_1d"] = row["close"] / reference - 1
        prices.loc[valid, "price_audit_status"] = "verified_proportional_price"


def apply_reform_references(inception: Path, prices: pd.DataFrame) -> dict[str, frozenset[str]]:
    folder = inception / "source" / "reconciliation"
    path = folder / "early_reform_references.json"
    if not path.is_file():
        return {}
    receipt = json.loads(path.read_bytes())
    table = folder / receipt["table"]
    if file_hash(table) != receipt["sha256"]:
        raise ValueError("The archived early price references changed")
    for filename, evidence in receipt.get("event_documents", {}).items():
        if file_hash(folder / filename) != evidence["sha256"]:
            raise ValueError(f"The archived corporate action document changed: {filename}")
    keys = ["trade_date", "instrument_id"]
    reference = pd.read_csv(table, dtype={key: str for key in keys}).rename(columns={"date": "trade_date"})
    candidates = prices.loc[prices["trade_date"].isin(reference["trade_date"]),
                            ["index_code", "weight_as_of", *keys, "close", "pre_close", "price_audit_status"]]
    match = candidates.reset_index().merge(reference, on=keys, validate="many_to_one")
    replace = match.loc[match["price_audit_status"].isin(VERIFIED)
                        & np.isclose(match["close"], match["observed_close"], rtol=0, atol=1e-7)
                        & np.isclose(match["pre_close"], match["original_reference"], rtol=0, atol=1e-7)].set_index("index")
    prices.loc[replace.index, "pre_close"] = replace["reconciled_reference"]
    prices.loc[replace.index, "qfq_return_1d"] = replace["close"] / replace["reconciled_reference"] - 1
    closing = replace.loc[replace["weight_as_of"].eq(replace["trade_date"])]
    return {code: frozenset(rows["trade_date"]) for code, rows in closing.groupby("index_code")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inception", type=Path, default=INCEPTION)
    parser.add_argument("--price-source", type=Path, default=DAILY_SOURCE)
    parser.add_argument("--corporate-actions", type=Path, default=CAPITAL_DIR)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=os.environ.get("INDEX_NAV_CJK_FONT"))
    parser.add_argument("--monthly", action="store_true", help="Run the month-end comparison only")
    args = parser.parse_args()
    index, schedule, weights, sessions = input_data(args.inception)
    index, schedule = maintenance_scope(index, schedule)
    actions = None
    reference_changes = {}
    if args.monthly:
        prices = read_price_panels(args.inception / "readiness")
    else:
        weights, listing = correct_observed_weights(args.inception, weights)
        actions = capital_events(args.corporate_actions)
        schedule = observed_schedule(weights, sessions, index)
        with TemporaryDirectory() as temporary:
            panel_directory = Path(temporary)
            required = required_prices(index, schedule, weights, sessions)
            audit_prices(args.inception, args.price_source, panel_directory, required, sessions)
            prices = read_price_panels(panel_directory)
        apply_listing_references(prices, listing)
        reference_changes = apply_reform_references(args.inception, prices)
    results, diagnostics, summaries = [], [], {}
    for code, benchmark in index.groupby("index_code", sort=True):
        result, issues = replicate(
            benchmark, schedule.loc[schedule["index_code"].eq(code)],
            weights.loc[weights["index_code"].eq(code)], prices.loc[prices["index_code"].eq(code)],
            reconcile_observed=not args.monthly,
            actions=actions,
            reference_change_days=reference_changes.get(code, frozenset()),
        )
        results.append(result)
        diagnostics.append(issues)
        summaries[code] = summarize(result)
    daily = pd.concat(results, ignore_index=True)
    destination = args.inception / "replication"
    if args.monthly:
        destination /= "monthly"
    destination.mkdir(parents=True, exist_ok=True)
    daily.to_csv(destination / "daily_nav.csv", index=False)
    pd.concat(diagnostics, ignore_index=True).to_csv(destination / "unverified_returns.csv", index=False)
    (destination / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    visualize(daily, summaries, args.figure, args.font, monthly=args.monthly)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
