"""Reprice the archived CSI 1000 research fills without changing the portfolio path."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.execution_costs import public_rates
from index_paths import ENHANCEMENT


SOURCE = ENHANCEMENT / "analysis/csi1000-frozen-scores-turnover-v3/cost-10/daily.csv"
REFERENCES = {
    "B0": "official",
    "F1": "B0",
    "xgb_top_bottom": "B0_week",
    "tail_biweekly_a": "B0_phase_a",
    "tail_biweekly_b": "B0_phase_b",
}
LEGACY_BP = 10
COMMISSION_BP = 3
SLIPPAGE_BP = (0, 3, 8, 15, 30)
WINDOWS = {
    "2022–2024": ("2022-01-01", "2024-12-31"),
    "2022–2023": ("2022-01-01", "2023-12-31"),
    "2024": ("2024-01-01", "2024-12-31"),
}
LABELS = {"B0": "Passive (monthly)", "tail_biweekly_a": "XGBoost (biweekly A)",
          "tail_biweekly_b": "XGBoost (biweekly B)", "xgb_top_bottom": "XGBoost (weekly)"}
COLORS = {"B0": "#8b7770", "tail_biweekly_a": "#08745b", "tail_biweekly_b": "#b9651a", "xgb_top_bottom": "#286996"}
YEAR = 252


def reconstruct_notional(source):
    """Use the existing symmetric fee ledger and cash conservation to infer both sides."""
    fields = ["net_return", "nav", "cost_fraction", "cash_weight", "official_return"]
    source = source.loc[:, ["trade_date", "strategy", *fields]].copy()
    source["trade_date"] = pd.to_datetime(source.trade_date, format="%Y-%m-%d")
    if (source.empty or source.trade_date.isna().any() or source.strategy.isna().any()
            or source.duplicated(["trade_date", "strategy"]).any()
            or not source.trade_date.between("2020-01-01", "2024-12-31").all()
            or not np.isfinite(source[fields]).to_numpy().all()
            or (source.nav <= 0).any() or (source.net_return <= -1).any()
            or (source.official_return <= -1).any() or (source.cost_fraction < 0).any()
            or not source.cash_weight.between(0, 1).all()):
        raise ValueError("Invalid archived execution and cash data")
    source = source.sort_values(["strategy", "trade_date"])
    if not source.groupby("strategy").trade_date.min().eq(pd.Timestamp("2020-01-02")).all():
        raise ValueError("Repricing requires the original all-cash start for every account")
    source["previous_nav"] = source.nav / (1 + source.net_return)
    prev_mark = source.groupby("strategy").nav.shift().fillna(source.previous_nav)
    if not np.allclose(source.previous_nav, prev_mark, rtol=0, atol=1e-4):
        raise ValueError("Reported daily return does not reconcile to NAV")
    source["cash"] = source.nav * source.cash_weight
    prior_cash = source.groupby("strategy").cash.shift().fillna(source.previous_nav)
    source["legacy_fee"] = source.previous_nav * source.cost_fraction
    gross = source.legacy_fee / (LEGACY_BP / 10000)
    sell_less_buy = source.cash - prior_cash + source.legacy_fee
    buy = (gross - sell_less_buy) / 2
    sell = (gross + sell_less_buy) / 2
    if (buy < -1e-4).any() or (sell < -1e-4).any():
        raise ValueError("Cash change exceeds the archived executed notional")
    source["buy_cny"] = buy.clip(lower=0)
    source["sell_cny"] = sell.clip(lower=0)
    return source


def reprice(book, *, slippage_bp=None, flat_bp=None):
    if (slippage_bp is None) == (flat_bp is None):
        raise ValueError("Select either a component scenario or one all-in rate")
    rate = flat_bp if flat_bp is not None else slippage_bp
    if not np.isfinite(rate) or rate < 0:
        raise ValueError("Fee and slippage scenarios require a finite nonnegative rate")
    result = book.copy()
    gross = result.buy_cny + result.sell_cny
    result["commission_cny"] = 0.
    result["stamp_cny"] = 0.
    result["transfer_cny"] = 0.
    result["slippage_cny"] = 0.
    if flat_bp is not None:
        result["total_cost_cny"] = gross * flat_bp / 10000
    else:
        stamp_bp, transfer_bp = public_rates(result.trade_date)
        result["commission_cny"] = gross * COMMISSION_BP / 10000
        result["stamp_cny"] = result.sell_cny * stamp_bp / 10000
        result["transfer_cny"] = gross * transfer_bp / 10000
        result["slippage_cny"] = gross * slippage_bp / 10000
        result["total_cost_cny"] = result[["commission_cny", "stamp_cny", "transfer_cny", "slippage_cny"]].sum(axis=1)
    adjust = (result.legacy_fee - result.total_cost_cny).groupby(result.strategy).cumsum()
    result["scenario_cash"] = result.cash + adjust
    result["scenario_nav"] = result.nav + adjust
    prev = result.groupby("strategy").scenario_nav.shift().fillna(result.previous_nav)
    if (result.scenario_nav <= 0).any():
        raise ValueError("Nonpositive NAV under the fixed-fill stress")
    result["scenario_return"] = result.scenario_nav / prev - 1
    result["funding_gap_cny"] = (-result.scenario_cash).clip(lower=0)
    return result


def annual(positive_growth):
    return positive_growth.prod() ** (YEAR / len(positive_growth)) - 1


def summarize(daily):
    rows = []
    for window, (first, last) in WINDOWS.items():
        sub = daily.loc[daily.trade_date.between(first, last)]
        by_date = sub.pivot(index="trade_date", columns="strategy", values="scenario_return")
        if by_date.empty or by_date.isna().any().any():
            raise ValueError("The strategies and controls must share a complete evaluation calendar")
        by_date["official"] = sub.drop_duplicates("trade_date").set_index("trade_date").official_return
        for name, ref in REFERENCES.items():
            r = by_date[name]
            wealth = (1 + r).cumprod()
            drawdown = (wealth / wealth.cummax().clip(lower=1) - 1).min()
            strat = sub.loc[sub.strategy.eq(name)]
            period_return = annual(1 + r)
            vol = r.std() * np.sqrt(YEAR)
            common = {
                "window": window, "start": r.index.min().date(), "end": r.index.max().date(),
                "days": len(r), "strategy": name, "annual_return": period_return, "annual_vol": vol,
                "sharpe_rf0": r.mean() * YEAR / vol if vol else np.nan,
                "max_drawdown": drawdown, "calmar": period_return / -drawdown if drawdown else np.nan,
                "one_way_turnover_previous_nav": (((strat.buy_cny + strat.sell_cny) / 2) / strat.previous_nav).mean() * YEAR,
                "annual_cost_fraction": (strat.total_cost_cny / strat.previous_nav).mean() * YEAR,
                "funding_gap_days": int(strat.funding_gap_cny.gt(.01).sum()),
                "max_funding_gap_cny": strat.funding_gap_cny.max(),
            }
            for reference in dict.fromkeys((ref, "official")):
                b = by_date[reference]
                excess = r - b
                te = excess.std() * np.sqrt(YEAR)
                rows.append({**common, "reference": reference, "annual_tracking_error": te,
                             "active_sharpe": excess.mean() * YEAR / te if te else np.nan,
                             "geometric_excess_annual": annual((1 + r) / (1 + b))})
    return pd.DataFrame(rows)


def plot_curves(daily, output):
    import matplotlib.pyplot as plt

    selected = daily.loc[daily.trade_date.between(*WINDOWS["2022–2024"])]
    curves = (1 + selected.pivot(index="trade_date", columns="strategy", values="scenario_return")).cumprod()
    official = (1 + selected.drop_duplicates("trade_date").set_index("trade_date").official_return).cumprod()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for name, label in LABELS.items():
        top.plot(curves[name], label=label, color=COLORS[name])
        if name != "B0":
            bottom.plot(100 * (curves[name] / curves[REFERENCES[name]] - 1), label=label, color=COLORS[name])
    top.plot(official, color="#39434c", linestyle="--", linewidth=1, label="Official total return")
    top.set_title("CSI 1000 · cost sensitivity with archived fills")
    top.set_ylabel("Cost-adjusted wealth")
    bottom.set_title("Against passive with the same rebalance schedule")
    bottom.set_ylabel("Cumulative excess (%)")
    bottom.axhline(0, color="#39434c", linewidth=.7)
    for axis in (top, bottom):
        axis.grid(alpha=.2)
        axis.legend(loc="best", fontsize=8, frameon=False)
    fig.text(.1, -.018, "2022–2024 · Fees plus 8 bp slippage per side · Fixed tape produces cash deficits in this scenario",
             fontsize=9, color="#39434c")
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.daily.read_bytes()
    source = pd.read_csv(BytesIO(payload))
    names = (set(REFERENCES) | set(REFERENCES.values())) - {"official"}
    if not names.issubset(source.strategy):
        raise ValueError("Missing a prespecified strategy or its same-schedule passive control")
    book = reconstruct_notional(source.loc[source.strategy.isin(names)])
    if (book.groupby("trade_date").official_return.nunique() != 1).any():
        raise ValueError("Official daily returns disagree between archive accounts")
    scenarios = {f"flat_{bp}bp": reprice(book, flat_bp=bp) for bp in (0, LEGACY_BP, 20)}
    scenarios.update({f"components_slip_{bp}bp": reprice(book, slippage_bp=bp) for bp in SLIPPAGE_BP})
    if not np.allclose(scenarios["flat_10bp"].scenario_nav, book.nav, rtol=0, atol=1e-4):
        raise ValueError("Legacy 10 bp NAV replay does not reconcile")
    args.output.mkdir(parents=True)
    pd.concat([summarize(rows).assign(scenario=name) for name, rows in scenarios.items()]).to_csv(
        args.output / "metrics.csv", index=False)
    scenario = scenarios["components_slip_8bp"]
    plot_curves(scenario, args.output / "cost_nav.png")
    columns = ["trade_date", "strategy", "official_return", "scenario_return", "scenario_nav", "buy_cny", "sell_cny",
               "commission_cny", "stamp_cny", "transfer_cny", "slippage_cny", "total_cost_cny", "funding_gap_cny"]
    pd.concat([rows[columns].assign(scenario=name) for name, rows in scenarios.items()]).to_csv(
        args.output / "daily.csv", index=False)
    (args.output / "manifest.json").write_text(json.dumps({
        "archive_sha256": sha256(payload).hexdigest(), "scope": "fixed_archived_fills", "archive_end": "2024-12-31",
        "starting_cash_from_archive": "all cash on 2020-01-02", "initial_fee_assumption_bp_per_side": LEGACY_BP,
        "commission_bp_per_side": COMMISSION_BP, "slippage_scenarios_bp_per_side": SLIPPAGE_BP,
        "controls": REFERENCES, "cutoff_windows": WINDOWS, "legacy_nav_reconciled": True,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
