"""Public reproducibility case for whole-share sizing and pre-open capacity tilts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_cost_aware_execution import synthetic_market
from index_build.physical_weekly import paired_metrics, replay_physical
from index_build.weekly_enhancement import WEEKLY


def sample_data(regime):
    weights, market, _ = synthetic_market(regime)
    dates = pd.DatetimeIndex(market).date
    first = (pd.Timestamp(dates[0]) - pd.offsets.BDay()).date()
    holdings_seed = np.full(len(next(iter(market.values()))), 10.)
    marks, states, tape = {}, {}, {}
    for stamp, day in zip(market, dates, strict=True):
        rows = market[stamp].set_index("security_id")
        reference = holdings_seed.copy()
        opening = (reference * rows.open.to_numpy() / 10.).round(2)
        closing = (reference * (1 + rows.qfq_return_1d.to_numpy())).round(2)
        holdings_seed = closing
        marks[day] = pd.DataFrame({"open": opening, "close": closing, "resolved": True}, index=rows.index)
        lag_adv = rows.prior_adv.fillna(12e6).to_numpy()
        expected = np.tile([1_500_000, 180_000], len(rows) // 2)
        # An opening drought is observed only when fills are simulated.
        actual = expected // 4 if regime == "weekly_flip" and day.day <= 10 else expected
        states[day] = pd.DataFrame({
            "instrument_id": rows.instrument_id, "reference": reference, "prior_adv": lag_adv,
            "prior_volatility": .03, "prior_auction_shares": expected, "is_st": False, "halted": False,
            "lower_limit": (reference * .9).round(2), "upper_limit": (reference * 1.1).round(2),
            "known_at": f"{day}T09:10:00+08:00",
        }, index=rows.index)
        tape[day] = pd.DataFrame({"instrument_id": rows.instrument_id, "auction_price": opening,
                                  "auction_volume_shares": actual}, index=rows.index)
    baskets = {}
    for strategy, rows in weights.groupby("strategy"):
        baskets[strategy] = {pd.Timestamp(stamp).date(): basket.set_index("security_id").target_weight
                             for stamp, basket in rows.groupby("trade_date")}
    return [first, *dates], baskets, marks, states, tape


def run():
    scenarios = []
    for regime in ("persistent", "weekly_flip"):
        calendar, targets, *inputs = sample_data(regime)
        passive = targets[WEEKLY.passive_control]
        active = targets[WEEKLY.primary_strategy]
        accounts, stats = {}, []
        for arm, goal, penalty in (("passive", passive, None), ("frozen_tilt", active, None),
                                   ("capacity_tilt", active, 3.)):
            ledger, account, _ = replay_physical(calendar, goal, *inputs, capital_cny=1e9,
                                                 passive=passive, penalty_bp=penalty)
            if (ledger.cash_cny.lt(0).any() or any(f.shares != int(f.shares) for f in account.fills)
                    or account.pending or ledger.tilt_scale.lt(0).any() or ledger.tilt_scale.gt(1).any()):
                raise RuntimeError("The physical account failed the share, cash or expiry checks")
            nav_lag = ledger.nav.shift().fillna(1e9)
            pnl = ledger.overnight_pnl_cny + ledger.intraday_pnl_cny - ledger.fees_cny - ledger.slippage_cny
            gap = (ledger.nav - nav_lag - pnl).abs().max()
            if gap > .020001:
                raise RuntimeError("The physical account failed NAV reconciliation")
            accounts[arm] = ledger.set_index("trade_date").net_return
            trades = ledger.desired_cny.gt(0)
            stats.append({"strategy": arm, "submitted_cny": ledger.submitted_cny.sum(),
                          "filled_cny_at_open": ledger.filled_cny_at_open.sum(),
                          "fees_plus_slippage_cny": (ledger.fees_cny + ledger.slippage_cny).sum(),
                          "mean_scale_on_order_days": ledger.loc[trades, "tilt_scale"].mean(),
                          "max_pnl_error_cny": gap})
        metrics = paired_metrics(pd.DataFrame(accounts), "passive").merge(pd.DataFrame(stats), validate="one_to_one")
        scenarios.append(metrics.assign(regime=regime, starting_capital_cny=1e9))
    return pd.concat(scenarios, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    with args.output.open("x") as output:
        result.to_csv(output, index=False, float_format="%.8f")
