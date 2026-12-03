"""The frozen CSI 1000 weekly enhancement research specification."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .execution_costs import CostModel


@dataclass(frozen=True)
class WeeklyPolicy:
    name: str = "csi1000-weekly-v1"
    index_code: str = "000852"
    official_total_return: str = "H00852"
    primary_strategy: str = "xgb_top_bottom"
    passive_control: str = "B0_week"
    rebalance_policy: str = "first_session_of_each_trading_week"
    signal_field: str = "xgboost_plain_score"
    tail_cut: float = .60
    minimum_score_coverage: float = .80
    maximum_active_share: float = .05
    maximum_name_deviation: float = .005
    absolute_weight_floor_for_cap: float = .01
    maximum_industry_deviation: float = .02
    maximum_beta_deviation: float = .05
    maximum_annual_tracking_error: float = .008
    capital_cny: int = 100_000_000
    prior_adv_fraction: float = .05
    execution_model: str = "funded_open"

    def manifest(self):
        return {**asdict(self), "costs": asdict(CostModel())}


WEEKLY = WeeklyPolicy()


def rebalance_dates(calendar, first, last):
    sessions = pd.Index(calendar)
    if not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("The exchange calendar must be ordered and unique")
    if first not in sessions or last not in sessions or first > last:
        raise ValueError("Both weekly schedule endpoints must be exchange sessions")
    in_scope = sessions[(sessions >= first) & (sessions <= last)]
    weeks = pd.to_datetime(in_scope).to_period("W-SUN")
    return set(in_scope[~weeks.duplicated()])


def scores_known_before(frame, securities, order_date):
    same_day = pd.Timestamp(order_date).normalize()
    observed = frame.reindex(securities)
    receipt = pd.to_datetime(observed["available_date"], errors="coerce", format="%Y-%m-%d")
    scores = pd.to_numeric(observed[WEEKLY.signal_field], errors="coerce")
    return scores.where(receipt.lt(same_day) & np.isfinite(scores))


def risk_bound(active, benchmark, industry, beta, factor_root, specific_variance):
    """Validate the existing overlay caps, then scale to the common active-risk budget."""
    a, b, h, beta, load, d = (np.asarray(x, dtype=float) for x in
                              (active, benchmark, industry, beta, factor_root, specific_variance))
    if (b.ndim != 1 or not b.size or any(x.shape != b.shape for x in (a, beta, d))
            or h.ndim != 2 or h.shape[0] != b.size or not h.shape[1]
            or load.ndim != 2 or load.shape[1] != b.size
            or not all(np.isfinite(x).all() for x in (a, b, h, beta, load, d)) or (d < 0).any()):
        raise ValueError("Finite point-in-time factor exposures and nonnegative specific risk are required")
    upper = np.minimum(np.maximum(WEEKLY.absolute_weight_floor_for_cap, b) - b, WEEKLY.maximum_name_deviation)
    tol = 1e-8
    if ((b < 0).any() or abs(b.sum() - 1) > tol or (a + b < -tol).any()
            or abs(a.sum()) > tol or np.abs(a).sum() / 2 > WEEKLY.maximum_active_share + tol
            or (a > upper + tol).any() or (a < -WEEKLY.maximum_name_deviation - tol).any()
            or np.max(np.abs(h.T @ a)) > WEEKLY.maximum_industry_deviation + tol
            or abs(beta @ a) > WEEKLY.maximum_beta_deviation + tol):
        raise ValueError("The weekly target exceeds its frozen portfolio limits")
    annual_te = np.sqrt(252 * (np.square(load @ a).sum() + d @ np.square(a)))
    return a * min(1., WEEKLY.maximum_annual_tracking_error / annual_te) if annual_te else a.copy()
