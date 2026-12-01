"""Exposure clocks and fair stock-score allocation contrasts."""

from pathlib import Path
import sys
import numpy as np
import pytest
import yaml
from quant_research.market_allocation import (
    score_tilt_weights,
    quartile_exposure,
    causal_smoothing,
)
from quant_research.close1d_allocation import read_portfolios


def test_tilt_keeps_slot_cash_risk_bounds_and_relative_score_order():
    b = np.array([0.1, 0.1, 0.1, 0.1])
    s = np.array([-9.0, -1.0, 1.0, 9.0])
    for mode in ["rank", "zscore"]:
        w = score_tilt_weights(b, s, mode)
        assert abs(w.sum() - 0.4) < 1e-12
        assert (
            np.all(np.diff(w) > 0)
            and w.min() >= 0.05 - 1e-12
            and w.max() <= 0.2 + 1e-12
        )
        np.testing.assert_allclose(score_tilt_weights(b, s + 300, mode), w, rtol=1e-12)
        np.testing.assert_allclose(score_tilt_weights(b, 5 * s, mode), w, rtol=1e-12)


def test_tilt_constant_signal_is_exact_risk_reference_and_no_empty_names():
    b = np.array([0.15, 0.25, 0.1])
    np.testing.assert_allclose(score_tilt_weights(b, [1, 1, 1], "rank"), b)
    assert not len(score_tilt_weights([], [], "rank"))
    extreme = score_tilt_weights([0.4, 0], [0, 1], "rank", strength=1)
    assert np.isfinite(extreme).all() and extreme.sum() == pytest.approx(0.4)
    with pytest.raises(ValueError):
        score_tilt_weights(b, [1, np.nan, 2], "rank")
    with pytest.raises(ValueError):
        score_tilt_weights(b, [1, 2], "rank")


def test_market_calibration_depends_on_training_reference_and_not_test_quantiles():
    training = np.linspace(-0.02, 0.03, 100)
    p = np.array([-0.03, 0.0, 0.04])
    e = quartile_exposure(p, training)
    assert e[0] == 0.2 and e[-1] == 1 and 0.2 < e[1] < 1
    np.testing.assert_array_equal(quartile_exposure(np.r_[p, 100.0], training)[:3], e)
    with pytest.raises(ValueError):
        quartile_exposure(p, np.ones(3))


def test_exposure_smoothing_is_causal_and_does_not_future_seed():
    a = causal_smoothing([0.2, 1, 0.2], 0.6, 5)
    b = causal_smoothing([0.2, 1, 1], 0.6, 5)
    np.testing.assert_array_equal(a[:2], b[:2])
    assert a[0] == pytest.approx(0.6 * 2 / 3 + 0.2 / 3)
    assert ((a >= 0.2) & (a <= 1)).all()


def test_ranking_source_and_weight_source_are_separate_but_validated(tmp_path):
    p = tmp_path / "p.yaml"
    policy = dict(
        source="risk_ranking",
        weight_score_source="pure",
        weighting="rank_alpha_tilt",
        output_transform="raw",
        volatility_weight_power=1,
        sleeves=5,
        adaptive_min=40,
        top_k=200,
        exit_rank=1300,
        weight_band=0.4,
        exposure_mode="external_oof",
    )
    p.write_text(yaml.safe_dump({"candidate": policy}))
    assert (
        read_portfolios(p, {"risk_ranking", "pure"}, 6000)["candidate"].source
        == "risk_ranking"
    )
    with pytest.raises(ValueError):
        read_portfolios(p, {"risk_ranking"}, 6000)


def test_v33_contrasts_keep_baseline_selection_risk_and_execution():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from research_market_allocation import design

    rows = design(2020)
    assert len(rows) == 16
    for r in rows:
        assert (
            not {
                "source",
                "volatility_weight_power",
                "weight_band",
                "exit_rank",
                "max_participation",
            }
            & r["settings"].keys()
        )
        if "tilt" in r["variant"]:
            assert r["settings"]["weight_score_source"].endswith("_raw")


def test_paired_interval_is_zero_for_identical_curves():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_market_allocation import paired_sharpe_interval

    r = np.linspace(-0.01, 0.012, 100)
    assert paired_sharpe_interval(r, r, repetitions=30) == [0, 0]
    with pytest.raises(ValueError):
        paired_sharpe_interval(r, r[:-1])
