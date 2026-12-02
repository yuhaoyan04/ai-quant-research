"""Long-only rank selection and target weights for the close1d replay."""

from dataclasses import dataclass
from collections import Counter
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import re

import yaml


@dataclass(frozen=True)
class PortfolioPolicy:
    source: str
    top_k: int = 100
    exit_rank: int | None = None
    rebalance_every: int = 1
    rebalance_offset: int = 0
    weight_band: float = 0.0
    weighting: str = "equal"
    minimum_amount_20d: int = 0
    max_participation: float | None = None
    without_costs: bool = False
    initial_cash_cny: int | None = None
    sleeves: int = 1
    output_transform: str | None = None
    weight_score_source: str | None = None
    risk_aversion: float = 8.0
    turnover_penalty_bps: float = 15.0
    transformed_score_bps: float = 50.0
    capacity_penalty_bps: float = 0.0
    hard_exit_rank: int | None = None
    max_replacements: int | None = None
    trade_to_band_edge: bool = False
    sector_limit: float | None = None
    exposure_mode: str | None = None
    risk_off_band: float | None = None
    max_equal_multiple: float = 2.0
    retain_amount_20d: int | None = None
    overlap_rank_bonus: int = 0
    tail_rank_bonus: int = 0
    adaptive_min: int | None = None
    adaptive_step: int = 50
    adaptive_coverage: float = 0.92
    planning_participation: float = 0.15
    slippage_multiplier: float = 1.0
    daily_risk_overlay: bool = False
    min_equal_multiple: float = 0.25
    morning_window: bool = False
    volatility_weight_power: float = 0.0
    entry_gate: str | None = None
    retention_gate: str | None = None
    execution_cash_mode: str = "legacy"
    average_fill_price: bool = False
    fee_scope: str = "parent"
    expire_window_orders: bool = False
    half_spread_tick_floor: float = 0.0
    smooth_impact_bps: float = 0.0
    max_account_name_weight: float | None = None
    volatility_impact_coefficient: float = 0.0
    touched_limit_capacity_fraction: float = 1.0
    optimizer_risk_aversion: float = 4.0
    optimizer_turnover_bps: float = 15.0
    qp_alpha_shrinkage: float = 0.25
    qp_market_shrinkage: float = 0.5
    stock_budget: float | None = None
    capacity_aware_members: bool = False
    stable_capacity_members: bool = False
    carry_target_intents: bool = False
    intent_horizon_sessions: int = 1

    @property
    def depth(self) -> int:
        if self.hard_exit_rank is not None:
            return self.hard_exit_rank
        return self.exit_rank if self.exit_rank is not None else self.top_k


def read_portfolios(
    path: Path, sources: set[str], depth: int
) -> dict[str, PortfolioPolicy]:
    policies = {
        key: PortfolioPolicy(**value)
        for key, value in yaml.safe_load(path.read_text()).items()
    }
    for key, p in policies.items():
        if (
            type(p.carry_target_intents) is not bool
            or type(p.intent_horizon_sessions) is not int
            or not 1 <= p.intent_horizon_sessions <= 5
            or p.carry_target_intents
            and p.stock_budget is None
            or not p.carry_target_intents
            and p.intent_horizon_sessions != 1
        ):
            raise ValueError(
                f"Invalid persistent target-intent configuration for {key}"
            )
        if (
            type(p.stable_capacity_members) is not bool
            or p.stable_capacity_members
            and not p.capacity_aware_members
        ):
            raise ValueError(
                f"Invalid stable liquidity membership configuration for {key}"
            )
        if (
            p.stock_budget is not None
            and (
                not 0 < p.stock_budget <= 1
                or p.weighting != "joint_cash_qp"
                or p.exposure_mode is not None
                or p.daily_risk_overlay
            )
            or type(p.capacity_aware_members) is not bool
            or p.capacity_aware_members
            and p.stock_budget is None
        ):
            raise ValueError(f"Invalid fixed investment-budget configuration for {key}")
        flexible = (
            p.entry_gate is not None
            or p.retain_amount_20d is not None
            or p.adaptive_min is not None
            or p.overlap_rank_bonus
            or p.tail_rank_bonus
        )
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9_]*", key)
            or p.source not in sources
            or not 1 <= p.top_k <= p.depth <= depth
            or not 0 <= p.rebalance_offset < p.rebalance_every
            or not 0 <= p.weight_band < 1
            or p.weighting
            not in {
                "equal",
                "rank",
                "score_tilt",
                "positive_raw",
                "softmax_raw",
                "rank_alpha_tilt",
                "zscore_alpha_tilt",
                "stock_cash_qp",
                "joint_cash_qp",
            }
            or p.weight_score_source is not None
            and (
                p.weight_score_source not in sources
                or p.weighting
                not in {
                    "rank_alpha_tilt",
                    "zscore_alpha_tilt",
                    "stock_cash_qp",
                    "joint_cash_qp",
                }
            )
            or p.weighting
            in {
                "rank_alpha_tilt",
                "zscore_alpha_tilt",
                "stock_cash_qp",
                "joint_cash_qp",
            }
            and (
                p.output_transform != "raw"
                or p.weight_score_source is None
                or p.capacity_penalty_bps
            )
            or p.initial_cash_cny is not None
            and p.initial_cash_cny <= 0
            or p.sleeves < 1
            or p.sleeves > 1
            and (p.rebalance_every != 1 or p.rebalance_offset != 0)
            or p.output_transform not in {None, "raw", "zscore", "rank"}
            or p.output_transform is not None
            and p.sleeves < 2
            or p.weighting == "score_tilt"
            and (p.output_transform is None or p.capacity_penalty_bps)
            or p.weighting in {"positive_raw", "softmax_raw"}
            and (
                p.output_transform != "raw"
                or p.capacity_penalty_bps
                or p.volatility_weight_power
            )
            or p.weighting in {"stock_cash_qp", "joint_cash_qp"}
            and p.volatility_weight_power
            or (p.hard_exit_rank is None) != (p.max_replacements is None)
            or p.hard_exit_rank is not None
            and (
                p.sleeves < 2
                or p.exit_rank is None
                or not p.top_k <= p.exit_rank <= p.hard_exit_rank
                or type(p.max_replacements) is not int
                or not 0 <= p.max_replacements <= p.top_k
            )
            or p.trade_to_band_edge
            and p.sleeves < 2
            or p.sector_limit is not None
            and (
                not 0 < p.sector_limit <= 1
                or p.sleeves < 2
                or int(p.top_k * p.sector_limit) < 1
                or p.weighting != "equal"
                or p.output_transform is not None
                or p.max_replacements is not None
            )
            or p.exposure_mode
            not in {
                None,
                "trend_drawdown",
                "dual_trend",
                "dual_hysteresis",
                "market_agreement",
                "dual_cash",
                "dual_floor20",
                "fast_cash",
                "multi_cash",
                "momentum_cash",
                "dual_vol",
                "drawdown_cash",
                "consensus_cash",
                "external_ridge",
                "external_boost",
                "external_consensus",
                "external_guarded",
                "external_constant",
                "external_ridge_smooth",
                "external_oof",
                "external_oof_smooth",
                "external_huber_oof",
            }
            or p.exposure_mode is not None
            and p.sleeves < 2
            or p.risk_off_band is not None
            and (p.exposure_mode is None or not 0 <= p.risk_off_band <= p.weight_band)
            or not 1 <= p.max_equal_multiple <= 5
            or not 0 <= p.min_equal_multiple <= 1
            or not 0 <= p.risk_aversion < float("inf")
            or not 0 <= p.turnover_penalty_bps < float("inf")
            or not 0 <= p.capacity_penalty_bps < float("inf")
            or (p.entry_gate is None) != (p.retention_gate is None)
            or p.entry_gate
            not in {None, "above20", "above60", "dd10", "dd20", "price5", "price3"}
            or p.retention_gate
            not in {None, "above20", "above60", "dd10", "dd20", "price5", "price3"}
            or p.volatility_weight_power not in {0, 1, 2}
            or p.volatility_weight_power
            and p.weighting not in {"rank_alpha_tilt", "zscore_alpha_tilt"}
            and (p.output_transform is not None or p.weighting != "equal")
            or not 0 < p.slippage_multiplier < float("inf")
            or p.daily_risk_overlay
            and (p.exposure_mode is None or p.sleeves < 2)
            or p.capacity_penalty_bps
            and p.output_transform is None
            or p.execution_cash_mode not in {"legacy", "window_start", "sell_first"}
            or p.fee_scope not in {"parent", "child"}
            or not 0 <= p.half_spread_tick_floor <= 5
            or not 0 <= p.smooth_impact_bps <= 1000
            or p.max_account_name_weight is not None
            and (p.sleeves < 2 or not 0 < p.max_account_name_weight <= 1)
            or type(p.average_fill_price) is not bool
            or type(p.expire_window_orders) is not bool
            or not 0 < p.transformed_score_bps < float("inf")
            or flexible
            and (
                p.sleeves < 2
                or p.weighting
                not in {
                    "equal",
                    "positive_raw",
                    "softmax_raw",
                    "rank_alpha_tilt",
                    "zscore_alpha_tilt",
                    "stock_cash_qp",
                    "joint_cash_qp",
                }
                or p.output_transform is not None
                and p.weighting
                not in {
                    "positive_raw",
                    "softmax_raw",
                    "rank_alpha_tilt",
                    "zscore_alpha_tilt",
                    "stock_cash_qp",
                    "joint_cash_qp",
                }
                or p.sector_limit is not None
            )
            or p.retain_amount_20d is not None
            and not 0 < p.retain_amount_20d <= p.minimum_amount_20d
            or type(p.overlap_rank_bonus) is not int
            or p.overlap_rank_bonus < 0
            or type(p.tail_rank_bonus) is not int
            or p.tail_rank_bonus < 0
            or p.adaptive_min is not None
            and (
                type(p.adaptive_min) is not int
                or not 1 <= p.adaptive_min <= p.top_k
                or type(p.adaptive_step) is not int
                or p.adaptive_step < 1
                or not 0 < p.adaptive_coverage <= 1
                or not 0 < p.planning_participation <= 0.25
            )
            or p.minimum_amount_20d < 0
            or p.max_participation is not None
            and not 0 < p.max_participation <= 1
            or not 0 <= p.volatility_impact_coefficient <= 3
            or not 0 < p.touched_limit_capacity_fraction <= 1
            or not 0 <= p.qp_alpha_shrinkage <= 1
            or not 0 <= p.qp_market_shrinkage <= 1
            or not 0 < p.optimizer_risk_aversion < 100
            or not 0 <= p.optimizer_turnover_bps <= 1000
        ):
            raise ValueError(f"Invalid portfolio configuration for {key}")
    if not policies:
        raise ValueError("Expected at least one portfolio")
    return policies


def retain_ranked(
    ordered: list[str],
    holdings: dict[str, int],
    top_k: int,
    *,
    soft_exit: int | None = None,
    max_replacements: int | None = None,
    shared_holdings: frozenset[str] = frozenset(),
    rank_bonus: int = 0,
    tail_advantage: dict[str, float] | None = None,
) -> list[str]:
    """Keep current holdings within the allowed ranks, then fill vacant slots by rank."""
    entry = ordered[:soft_exit]
    kept = set([sid for sid in entry if sid in holdings][:top_k])
    if max_replacements is not None:
        marginal = [sid for sid in ordered[soft_exit:] if sid in holdings][
            : top_k - len(kept)
        ]
        kept.update(marginal[: max(0, len(marginal) - max_replacements)])
    recruits = entry
    if rank_bonus or tail_advantage:
        advantage = tail_advantage or {}
        recruits = [
            sid
            for _, sid in sorted(
                enumerate(entry),
                key=lambda pair: pair[0]
                - rank_bonus * (pair[1] in shared_holdings)
                - advantage.get(pair[1], 0),
            )
        ]
    added = set([sid for sid in recruits if sid not in kept][: top_k - len(kept)])
    return [sid for sid in ordered if sid in kept or sid in added]


def retain_diversified(
    ordered: list[str],
    holdings: dict[str, int],
    top_k: int,
    sectors: dict[str, str],
    sector_limit: float,
) -> list[str]:
    """Prefer incumbent names while enforcing the sector count in the target."""
    maximum = int(top_k * Decimal(str(sector_limit)))
    counts, retained = Counter(), set()
    for is_held in (True, False):
        for sid in ordered:
            if (sid in holdings) != is_held:
                continue
            sector = sectors.get(sid, "unknown")
            if counts[sector] < maximum:
                counts[sector] += 1
                retained.add(sid)
                if len(retained) == top_k:
                    return [name for name in ordered if name in retained]
    return [name for name in ordered if name in retained]


def choose_breadth(
    choices: list[tuple[int, list[str]]],
    attainable: dict[str, float],
    budget: float,
    coverage: float,
    last_size: int | None,
) -> tuple[int, list[str], float]:
    """Pick the smallest affordable basket, moving at most one configured step per refresh."""
    fractions = [
        sum(min(budget / size, attainable[name]) for name in selected) / budget
        for size, selected in choices
    ]
    passes = [i for i, ratio in enumerate(fractions) if ratio >= coverage]
    optimal = (
        passes[0]
        if passes
        else max(range(len(choices)), key=lambda idx: fractions[idx])
    )
    if last_size is not None:
        previous = min(
            range(len(choices)), key=lambda idx: abs(choices[idx][0] - last_size)
        )
        optimal = min(previous + 1, max(previous - 1, optimal))
    size, selected = choices[optimal]
    return size, selected, fractions[optimal]


def target_weights(top_k: int, weighting: str) -> tuple[Decimal, ...]:
    equal = Decimal(1) / top_k
    if (
        weighting
        in {
            "equal",
            "score_tilt",
            "positive_raw",
            "softmax_raw",
            "rank_alpha_tilt",
            "zscore_alpha_tilt",
            "stock_cash_qp",
            "joint_cash_qp",
        }
        or top_k == 1
    ):
        return (equal,) * top_k
    return tuple(
        equal * (Decimal("1.5") - Decimal(i) / (top_k - 1)) for i in range(top_k)
    )


def trade_band_target(held: int, target: int, band: Decimal, to_edge: bool) -> int:
    distance = target * band
    if abs(held - target) <= distance:
        return held
    if not to_edge or not held or not target:
        return target
    if held < target:
        return int((target - distance).to_integral_value(rounding=ROUND_CEILING))
    return int(target + distance)


def cap_account_targets(desired, holdings, references, nav, cap):
    """Cap the *combined* pretrade intent; blocked sales can still leave excess risk.

    Do not redistribute clipped budgets into other names. Without a current
    visible reference, allow no increase beyond actual aggregate inventory.
    Integer allocation preserves the cap exactly across sleeves.
    """
    from quant_research.close1d_sleeves import split_units

    result = [dict(target) for target in desired]
    names = sorted(set().union(*(target.keys() for target in desired)))
    clipped, unpriced = 0, 0
    max_weight = Decimal(0)
    for sid in names:
        weights = [target.get(sid, 0) for target in result]
        total = sum(weights)
        price = references.get(sid)
        if price is None:
            unpriced += 1
            allowed = min(total, holdings.get(sid, 0))
        else:
            if price <= 0 or nav < 0:
                raise ValueError("Expected valid pretrade prices and NAV")
            allowed = min(total, int(nav * cap / price))
            if nav:
                max_weight = max(max_weight, allowed * price / nav)
        if allowed < total:
            clipped += 1
            sizes = split_units(allowed, weights)
            for target, size in zip(result, sizes, strict=True):
                if size:
                    target[sid] = size
                else:
                    target.pop(sid, None)
    return result, {
        "name_cap_clipped": clipped,
        "name_cap_unpriced": unpriced,
        "pretrade_target_max_weight": float(max_weight),
    }
