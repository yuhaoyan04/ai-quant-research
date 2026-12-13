import numpy as np
from index_research.risk import (
    shrink_factor,
    specific_shrink,
    raw_beta,
    identity_buffer,
)
from index_research.risk import fit_cross_section, INDUSTRIES


def test_factor_root_reconstructs_psd_covariance_even_with_collinear_industries():
    rng = np.random.default_rng(19)
    base = rng.normal(size=(252, 4)) * 0.01
    history = np.column_stack([base, base[:, 0] + base[:, 1], np.zeros(252)])
    covariance, root, shrink = shrink_factor(history)
    assert np.linalg.eigvalsh(covariance).min() > -1e-12
    assert np.allclose(root.T @ root, covariance, atol=1e-14)
    assert 0 <= shrink <= 1


def test_identification_constraint_preserves_full_cross_section_fit():
    rng = np.random.default_rng(29)
    groups = np.repeat(np.arange(4), 100)
    x = rng.normal(size=(400, 3))
    industry = np.array([0.003, -0.001, 0.002, -0.004])
    y = 0.01 + industry[groups] + x @ np.array([0.002, -0.003, 0.001])
    f, residual, eligible, _, _ = fit_cross_section(
        y,
        groups,
        x,
        np.ones_like(x, dtype=bool),
        np.ones(400),
        np.ones(400, dtype=bool),
    )
    mass = np.bincount(groups, minlength=len(INDUSTRIES)) / 400
    assert abs(mass @ f[1 : 1 + len(INDUSTRIES)]) < 1e-12
    assert np.max(np.abs(residual)) < 1e-12


def test_unknown_specific_history_and_stale_positions_keep_conservative_risk():
    rng = np.random.default_rng(41)
    history = rng.normal(scale=0.02, size=(252, 10))
    history[:, 9] = np.nan
    d, n, uncertain = specific_shrink(
        history, np.zeros(10), np.array([0] * 8 + [30, 0])
    )
    assert np.isfinite(d).all() and (d > 0).all()
    assert uncertain[8] and uncertain[9] and n[9] == 0
    assert d[9] >= 2 * np.median(np.var(history[:, :9], axis=0, ddof=1)) * (1 - 1e-12)


def test_raw_beta_units_are_not_cross_section_standardized():
    m = np.linspace(-0.02, 0.02, 252)
    history = np.column_stack([m, 2 * m, np.full(252, np.nan)])
    beta, n = raw_beta(history, m)
    assert np.isclose(beta[0], 1.0)
    assert np.isclose(beta[1], 1 + 252 / 312)
    assert beta[2] == 1 and n[2] == 0


def test_legal_ticker_updates_cannot_mutate_stable_id_index():
    import pandas as pd

    ids = pd.Index(["sz.000043", "sz.000100"])
    ids.get_loc("sz.000043")
    instruments = identity_buffer(ids)
    instruments[0] = "sz.001914"
    assert ids[0] == "sz.000043" and ids.get_loc("sz.000043") == 0


def test_financial_value_exposure_is_absent_from_new_model():
    from index_research.risk import STYLES, NAMES

    assert STYLES == ["size", "momentum"]
    assert "value" not in NAMES
    assert len(NAMES) == 24


def test_new_price_beta_standardization_uses_only_current_mature_price_history():
    from index_research.risk import price_beta_style

    beta = np.r_[np.linspace(0.5, 1.5, 200), 1e9, -1e9]
    n = np.r_[np.full(201, 252), 0]
    age = np.r_[np.zeros(200), 10, 0]
    style, stale, summary = price_beta_style(beta, n, age)
    assert np.isclose(style[:200].mean(), 0, atol=1e-12)
    assert np.isclose(style[:200].std(), 1, atol=1e-12)
    assert stale[-2:].all() and not stale[:200].any()
    assert summary["eligible"] == 200 and summary["winsor_high"] < 2
