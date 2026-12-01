from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from quant_research.close1d_allocation import (
    choose_breadth,
    retain_diversified,
    retain_ranked,
    trade_band_target,
)
from quant_research.close5d_optimizer import (
    CandidateScores,
    ReturnHistory,
    optimize_weights,
    score_tilt,
    window_liquidity,
)


def test_optimizer_uses_positive_bounded_weights_and_respects_turnover_penalty():
    alpha = np.array([0.004, 0.002, 0.001, -0.002])
    covariance = np.eye(4) * 0.004
    previous = np.array([0.2, 0.25, 0.25, 0.3])
    passive = np.zeros(4)
    aggressive = optimize_weights(alpha, covariance, passive, previous, 0)
    cautious = optimize_weights(alpha, covariance, passive, previous, 0.02)
    assert aggressive[0] > aggressive[3]
    assert aggressive.min() >= 0.25 / 4
    assert aggressive.max() <= 2 / 4
    np.testing.assert_allclose(aggressive.sum(), 1, rtol=0, atol=1e-7)
    np.testing.assert_allclose(cautious, previous, rtol=0, atol=1e-7)


def test_covariance_excludes_observations_after_the_signal_session():
    start = date(2020, 1, 1)
    dates = np.array(
        [start + timedelta(days=i) for i in range(61)], dtype="datetime64[D]"
    )
    values = np.column_stack([np.sin(np.arange(61)) / 100, np.cos(np.arange(61)) / 100])
    history = ReturnHistory(dates, pd.Index(["A", "B"]), values, np.zeros(61))
    signal = start + timedelta(days=59)
    expected = history.covariance(signal, ["A", "B"]).copy()
    values[-1] = 300
    np.testing.assert_array_equal(history.covariance(signal, ["A", "B"]), expected)


def test_window_capacity_uses_completed_sessions_and_deflects_infeasible_turnover():
    sessions = pd.date_range("2024-01-02", periods=21, freq="B")
    values = pd.DataFrame(
        {
            "trade_date": sessions,
            "security_id": "A",
            "trades_valid": True,
            "amount": [10_000.0] * 20 + [1_000_000.0],
        }
    )
    history = window_liquidity(values)
    previous = np.array([0.25] * 4)
    cap = history.weights(sessions[-2].date(), ["A", "B", "C", "D"], 100_000, 0.25)
    np.testing.assert_allclose(cap, [0.025, 0, 0, 0])
    alpha = np.array([0.01, 0.001, -0.001, -0.009])
    unconstrained = optimize_weights(alpha, np.zeros((4, 4)), np.zeros(4), previous, 0)
    adjusted = optimize_weights(
        alpha, np.zeros((4, 4)), np.zeros(4), previous, 0, cap, 0.02
    )
    assert np.abs(adjusted - previous).sum() < np.abs(unconstrained - previous).sum()
    np.testing.assert_allclose(adjusted.sum(), 1, atol=1e-7)


def test_staged_score_book_preserves_the_units_and_requested_security_order():
    book = CandidateScores(
        pd.Index(["B", "A"]), np.array([[0.015, 1.5, 0.8], [-0.005, -0.5, -0.2]])
    )
    requested = ["A", "B"]
    np.testing.assert_allclose(book.select(requested, "raw", 50), [-0.005, 0.015])
    np.testing.assert_allclose(book.select(requested, "zscore", 50), [-0.0025, 0.0075])
    np.testing.assert_allclose(
        book.select(requested, "rank", 50), np.array([-0.2, 0.8]) * 0.005 * np.sqrt(3)
    )


def test_replacement_cap_excludes_mandatory_turnover_and_preserves_target_size():
    held = dict.fromkeys(["C", "D", "E", "FORCED_EXIT"], 100)
    ranked_eligible = ["A", "B", "C", "D", "E"]
    assert retain_ranked(ranked_eligible, held, 4, soft_exit=3, max_replacements=0) == [
        "A",
        "C",
        "D",
        "E",
    ]
    assert retain_ranked(ranked_eligible, held, 4, soft_exit=3, max_replacements=1) == [
        "A",
        "B",
        "C",
        "D",
    ]


def test_boundary_trades_leave_small_moves_alone_and_preserve_full_new_entries():
    band = Decimal(".4")
    assert [
        trade_band_target(held, 100, band, True) for held in (0, 49, 60, 125, 151)
    ] == [100, 60, 60, 125, 140]


def test_score_tilt_is_order_preserving_and_bounded_for_large_score_gaps():
    w = score_tilt(np.array([-0.5, -0.005, 0.005, 0.5]))
    np.testing.assert_allclose(w.sum(), 1)
    assert np.all(np.diff(w) > 0)
    assert np.all((w >= 0.5 / len(w)) & (w <= 1.5 / len(w)))


def test_sector_cap_prefers_incumbents_and_counts_unknown_as_one_group():
    names = list("ABCDEFGH")
    groups = {"A": "one", "B": "one", "C": "one", "D": "two", "E": "two", "F": "two"}
    result = retain_diversified(names, {"C": 100, "F": 100}, 4, groups, 0.5)
    assert result == list("ACDF")


def test_shared_holdings_can_fill_vacancies_without_displacing_an_eligible_incumbent():
    names = list("ABCDE")
    picked = retain_ranked(
        names, {"C": 100}, 2, shared_holdings=frozenset("D"), rank_bonus=4
    )
    assert picked == ["C", "D"]


def test_tail_liquidity_only_prioritizes_the_remaining_slots():
    picked = retain_ranked(list("ABCD"), {"C": 100}, 2, tail_advantage={"D": 4.0})
    assert picked == ["C", "D"]


def test_capacity_breadth_uses_smallest_passing_count_and_limits_step_changes():
    choices = [(1, ["A"]), (2, ["A", "B"]), (3, ["A", "B", "C"])]
    capacity = {"A": 70, "B": 45, "C": 0}
    assert choose_breadth(choices, capacity, 100, 0.9, None) == (2, ["A", "B"], 0.95)
    capacity = {"A": 100, "B": 50, "C": 50}
    assert choose_breadth(choices, capacity, 100, 0.9, 3) == (2, ["A", "B"], 1.0)


def test_strict_optimizer_caps_positions_at_one_and_a_half_equivalent_weights():
    alpha = np.array([0.012, 0.006, 0, -0.002])
    w = optimize_weights(
        alpha,
        np.eye(4) * 0.001,
        np.zeros(4),
        np.full(4, 0.25),
        0,
        max_equal_multiple=1.5,
    )
    assert w.max() <= 1.5 / 4
    np.testing.assert_allclose(w.sum(), 1, atol=1e-7)


def test_sparse_optimizer_can_drop_weak_names_with_a_concentration_cap():
    alpha = np.array([0.02, 0.015, 0.005, 0, -0.01, -0.02])
    weights = optimize_weights(
        alpha,
        np.eye(6) * 0.001,
        np.zeros(6),
        np.full(6, 1 / 6),
        0,
        max_equal_multiple=3,
        min_equal_multiple=0,
    )
    assert weights.min() >= 0 and weights.max() <= 0.5
    assert np.count_nonzero(weights < 1e-6) >= 2
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-6)


def test_inverse_volatility_uses_only_signal_history_and_caps_weights():
    from quant_research.close5d_optimizer import (
        ReturnHistory,
        inverse_volatility_weights,
    )
    from datetime import date

    dates = pd.bdate_range("2020-01-01", periods=150).to_numpy(dtype="datetime64[D]")
    rng = np.random.default_rng(42)
    values = rng.normal(size=(150, 3)) * np.array([0.005, 0.02, 0.08])
    history = ReturnHistory(dates, pd.Index(["a", "b", "c"]), values, np.zeros(150))
    signal = dates[99].astype(object)
    weights = inverse_volatility_weights(history, signal, ["a", "b", "c"], 1)
    assert weights[0] > weights[1] > weights[2] and abs(weights.sum() - 1) < 1e-10
    assert (weights >= 0.5 / 3 - 1e-12).all() and (weights <= 2 / 3 + 1e-12).all()
    values[100:] *= 10000
    np.testing.assert_array_equal(
        weights, inverse_volatility_weights(history, signal, ["a", "b", "c"], 1)
    )


def test_inverse_volatility_keeps_cash_for_unfilled_nominal_slots():
    from quant_research.close5d_optimizer import (
        ReturnHistory,
        inverse_volatility_weights,
    )

    dates = pd.bdate_range("2020-01-01", periods=80).to_numpy(dtype="datetime64[D]")
    values = np.zeros((80, 1))
    history = ReturnHistory(dates, pd.Index(["a"]), values, np.zeros(80))
    # One eligible name out of two planned slots keeps the other half as cash.
    weights = inverse_volatility_weights(
        history, dates[-1].astype(object), ["a"], 1, 0.5
    )
    np.testing.assert_allclose(weights, [0.5], rtol=0, atol=1e-12)
