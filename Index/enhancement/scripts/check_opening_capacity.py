"""Run frozen weekly targets over synthetic opening-auction volume."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_cost_aware_execution import synthetic_market
from index_build.execution_costs import CostModel
from index_build.weekly_enhancement import WEEKLY
from study_index_execution import INSTITUTIONAL_CAPITAL_CNY, replay


def run_capacity_check():
    weights, market, official = synthetic_market("weekly_flip")
    # Deterministic shares in the opening call auction, distinct from daily ADV.
    auction = {day: pd.Series(np.tile([1_500_000, 300_000], len(rows) // 2), index=rows.security_id)
               for day, rows in market.items()}
    stats = []
    for capital in (WEEKLY.capital_cny, INSTITUTIONAL_CAPITAL_CNY):
        ledger = replay(weights, market, official, "open", 0, cost_model=CostModel(add_exchange_fees=True),
                        prior_close_sizing=True, capital_cny=capital, auction_volume=auction)
        for strategy, account in ledger.groupby("strategy"):
            prev_nav = account.nav.shift().fillna(capital)
            error = (account.nav.diff().fillna(account.nav.iloc[0] - capital)
                     - account.overnight_pnl_cny - account.intraday_pnl_cny
                     + account.cost_fraction * prev_nav)
            nav_open_before_fills = prev_nav + account.overnight_pnl_cny
            stats.append({
                "starting_capital_cny": capital, "strategy": strategy, "sessions": len(account),
                "opening_day_fill_pct": 100 * account.filled_cny.iloc[0] / account.desired_cny.iloc[0],
                "all_orders_fill_pct": 100 * account.filled_cny.sum() / account.desired_cny.sum(),
                "total_notional_cny": account.filled_cny.sum(),
                "total_cost_cny": (account.cost_fraction * prev_nav).sum(),
                "impact_bp_of_filled_notional": 1e4 * account.impact_cny.sum() / account.filled_cny.sum(),
                "sum_daily_one_way_turnover_pct": (account.filled_cny / (2 * nav_open_before_fills)).sum() * 100,
                "max_pnl_reconciliation_error_cny": error.abs().max(),
            })
    return pd.DataFrame(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_capacity_check()
    with args.output.open("x") as file:
        result.to_csv(file, index=False, float_format="%.8f")
