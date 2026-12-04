"""Exercise both weekly sizing arms on a deterministic synthetic exchange."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.execution_costs import CostModel
from index_build.weekly_enhancement import WEEKLY
from study_index_execution import COMPARISON_ARMS, FILL_DIAGNOSTICS, OVERLAY_PENALTY_BP, paired_arm_metrics, replay


def synthetic_market(regime):
    sessions = pd.bdate_range("2024-01-02", periods=80)
    weeks = sessions.to_period("W-SUN")
    days = sessions.strftime("%Y-%m-%d")
    tickers = [f"asset-{n:03d}" for n in range(160)]
    sectors = np.tile([-1., 1.], len(tickers) // 2)
    market, targets = {}, []
    for k, (day, week) in enumerate(zip(days, weeks, strict=True)):
        cycle = weeks.unique().get_loc(week)
        signal = sectors if regime == "persistent" else sectors * (-1.) ** cycle
        opening = 1 + .004 * sectors * (-1.) ** k
        total = 1 + .0003 + .0012 * sectors
        adv = np.where(sectors > 0, 12e6, 30e6)
        if cycle == 7:
            adv[::16] = np.nan
        market[day] = pd.DataFrame({
            "trade_date": day, "security_id": tickers,
            "instrument_id": [f"sh.{600000+n}" for n in range(len(tickers))],
            "open": 10 * opening, "close": 10 * total, "pre_close": 10.,
            "is_st": 0, "observed_trade": True, "qfq_status": "linked",
            "qfq_return_1d": total - 1, "trade_status": 1,
            "prior_adv": adv, "prior_volatility": .03,
        })
        if not k or week != weeks[k - 1]:
            for name, tilt in ((WEEKLY.passive_control, 0.), (WEEKLY.primary_strategy, .0006)):
                targets.append(pd.DataFrame({"trade_date": day, "security_id": tickers,
                                             "strategy": name, "target_weight": 1 / len(tickers) + tilt * signal}))
    return pd.concat(targets, ignore_index=True), market, pd.Series(.0003, index=days)


def comparison():
    metrics = []
    for regime in ("persistent", "weekly_flip"):
        targets, market, official = synthetic_market(regime)
        references, arms = [], []
        for variant, arm, penalty in zip(COMPARISON_ARMS, ("full_tilt", "cost_aware"),
                                        (None, OVERLAY_PENALTY_BP), strict=True):
            ledger = replay(targets, market, official, "open", 0, cost_model=CostModel(),
                            prior_close_sizing=True, overlay_penalty_bp=penalty)
            reconciled = ledger[list(FILL_DIAGNOSTICS[1:])].sum(axis=1)
            if (ledger.cash_cny.lt(0).any() or ledger.nav.le(0).any()
                    or not np.allclose(ledger.desired_cny, reconciled, rtol=0, atol=1e-4)):
                raise RuntimeError("Synthetic funded account failed reconciliation")
            active = ledger.loc[ledger.strategy.eq(WEEKLY.primary_strategy)]
            passive = ledger.loc[ledger.strategy.eq(WEEKLY.passive_control)]
            arms.append(active.assign(variant=variant))
            references.append(passive.reset_index(drop=True))
            # Four weeks of common account warm-up are excluded from the summary.
            a = active.iloc[20:]
            b = passive.iloc[20:]
            relative = (1 + a.net_return).prod() / (1 + b.net_return).prod() - 1
            metrics.append({"regime": regime, "arm": arm, "sessions": len(a),
                            "turnover_one_way_pct": a.turnover_one_way.sum() * 100,
                            "fees_bp_of_daily_nav": a.cost_fraction.sum() * 1e4,
                            "net_excess_bp": relative * 1e4,
                            "mean_selected_scale": a.overlay_scale.mean() if penalty is not None else 1.,
                            "max_order_reconciliation_cny": np.abs(ledger.desired_cny - reconciled).max()})
        pd.testing.assert_frame_equal(*references)
        dates = list(official.index)
        impact = paired_arm_metrics(pd.concat(arms), [("synthetic", (dates[20], dates[-1]))]).iloc[0]
        if regime == "weekly_flip" and not (
                impact.turnover_reduction_annual > 0 and impact.cost_reduction_annual > 0
                and impact.geometric_net_change_annual < 0):
            raise RuntimeError("Paired account effects do not match the synthetic stress comparison")
    return pd.DataFrame(metrics)


def check_order_clock():
    targets, market, official = synthetic_market("persistent")
    first = official.index[0]
    delta = .01
    original = replay(targets, market, official, "open", 0, cost_model=CostModel(), prior_close_sizing=True)
    shocked = dict(market)
    shocked[first] = market[first].assign(open=market[first].open * (1 + delta))
    stressed = replay(targets, shocked, official, "open", 0, cost_model=CostModel(), prior_close_sizing=True)
    if not np.allclose(stressed.loc[stressed.trade_date.eq(first), "desired_cny"],
                       original.loc[original.trade_date.eq(first), "desired_cny"] * (1 + delta), rtol=1e-12):
        raise RuntimeError("Opening prices changed the pre-sized order quantities")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_order_clock()
    with args.output.open("x") as file:
        comparison().to_csv(file, index=False, float_format="%.8f")
