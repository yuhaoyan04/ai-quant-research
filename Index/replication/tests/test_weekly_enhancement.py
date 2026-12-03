import numpy as np
import pandas as pd
import pytest

from index_build.weekly_enhancement import WEEKLY, rebalance_dates, risk_bound, scores_known_before


def test_weekly_dates_cover_short_weeks_and_ignore_closed_weeks():
    sessions = ["2024-09-12", "2024-09-13", "2024-09-18", "2024-09-19", "2024-10-08"]
    assert rebalance_dates(sessions, sessions[0], sessions[-1]) == {"2024-09-12", "2024-09-18", "2024-10-08"}
    with pytest.raises(ValueError, match="exchange sessions"):
        rebalance_dates(sessions, sessions[0], "2024-09-17")


def test_weekly_signal_requires_proof_of_prior_day_availability():
    frame = pd.DataFrame({"available_date": ["2024-01-05", "2024-01-08", None],
                          WEEKLY.signal_field: [.1, .3, .5]}, index=["old", "same_day", "unknown"])
    seen = scores_known_before(frame, ["old", "same_day", "unknown", "absent"], "2024-01-08")
    assert seen.dropna().to_dict() == {"old": .1}


def test_weekly_risk_scaling_keeps_the_portfolio_limits():
    benchmark = np.array([.005, .995])
    active = np.array([.005, -.005])
    industry = np.ones((2, 1))
    beta = np.ones(2)
    factor_root = np.array([[.1, -.1]])
    variance = np.array([.005, .005])
    target = risk_bound(active, benchmark, industry, beta, factor_root, variance)
    assert target.sum() == pytest.approx(0)
    assert np.max(np.abs(target)) < .005
    actual = np.sqrt(252 * (np.square(factor_root @ target).sum() + variance @ target ** 2))
    assert actual == pytest.approx(WEEKLY.maximum_annual_tracking_error)
    with pytest.raises(ValueError, match="portfolio limits"):
        risk_bound(2 * active, benchmark, industry, beta, factor_root, variance)
