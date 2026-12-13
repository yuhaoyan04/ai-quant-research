import numpy as np
import pandas as pd
import pytest
from index_research import signals as shapes


def test_cardinal_matches_rank_eligible_first_two_moments_and_order():
    raw = np.array([-10.0, -0.2, -0.2, 0.0, 0.001, 2.0, 30.0])
    before = raw.copy()
    z, r = shapes.cardinal_map(raw)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_allclose(z.mean(), r.mean(), atol=1e-15)
    np.testing.assert_allclose(z.std(ddof=0), r.std(ddof=0), rtol=1e-14)
    np.testing.assert_allclose(shapes.correlation(z, raw, rank=True), 1.0, rtol=1e-14)
    assert not np.allclose(z, r)


def test_cardinal_ignores_prediction_units_and_neutralizes_constants():
    raw = np.array([-4.0, 0.0, 1.0, 10.0])
    a, _ = shapes.cardinal_map(raw)
    b, _ = shapes.cardinal_map(7 * raw + 3)
    np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-15)
    for raw in [np.ones(5), np.array([8.0]), np.array([])]:
        z, r = shapes.cardinal_map(raw)
        np.testing.assert_array_equal(z, np.zeros(len(raw)))
        np.testing.assert_array_equal(r, np.zeros(len(raw)))
    with pytest.raises(ValueError):
        shapes.cardinal_map([1, np.nan])


def test_threshold_and_noneligible_fallback_are_exact_before_full_scale():
    old = np.array([0.4, -0.1, 0.2, -0.3, 0.05])
    raw = np.array([-2.0, -1.0, 0.0, 20.0, np.nan])
    eligible = np.array([1, 1, 1, 1, 0], dtype=bool)
    score, meta = shapes.cardinal_book(raw, eligible, old)
    assert not meta["date_fallback"] and meta["pre_full_book"][-1] == old[-1]
    np.testing.assert_allclose(score.std(ddof=0), old.std(ddof=0), rtol=1e-14)
    np.testing.assert_allclose(score.mean(), 0, atol=1e-15)
    eligible[3] = False
    score, meta = shapes.cardinal_book(raw, eligible, old)
    assert meta["date_fallback"]
    np.testing.assert_array_equal(meta["pre_full_book"], old)
    np.testing.assert_allclose(score, old - old.mean(), rtol=1e-14, atol=1e-15)


def test_cardinal_fallback_can_change_global_rank_without_changing_eligible_rank():
    old = np.array([0.4, -0.1, 0.2, -0.3, 0.4])
    raw = np.array([-2.0, -1.0, 0.0, 20.0, np.nan])
    eligible = np.array([1, 1, 1, 1, 0], dtype=bool)
    score, meta = shapes.cardinal_book(raw, eligible, old)
    control = shapes.rank_book(raw, eligible, old)
    assert shapes.correlation(score, control, rank=True) < 1
    np.testing.assert_allclose(
        shapes.correlation(score[eligible], raw[eligible], rank=True), 1, rtol=1e-14
    )


def test_cubic_preserves_order_and_scale_but_final_centering_can_move_sign():
    old = np.array([-1.0, -0.1, 0.0, 0.1, 0.1, 5.0])
    before = old.copy()
    score, degenerate = shapes.cubic_book(old, old)
    assert not degenerate
    np.testing.assert_array_equal(old, before)
    assert np.all(np.diff(score[np.argsort(old)]) >= 0)
    np.testing.assert_allclose(shapes.correlation(score, old, rank=True), 1, rtol=1e-14)
    np.testing.assert_allclose(score.std(ddof=0), old.std(ddof=0), rtol=1e-14)
    assert (score[old > 0] < 0).any()


def test_eligible_constant_and_full_book_degenerate_fallback_are_distinct():
    old = np.array([-0.3, -0.1, 0.1, 0.3])
    score, meta = shapes.cardinal_book(np.ones(4), np.ones(4, dtype=bool), old)
    np.testing.assert_array_equal(meta["eligible_mapped"], np.zeros(4))
    assert meta["degenerate"]
    np.testing.assert_array_equal(score, old - old.mean())
    score, meta = shapes.cardinal_book(np.ones(4), np.ones(4, dtype=bool), np.ones(4))
    np.testing.assert_array_equal(score, np.zeros(4))
