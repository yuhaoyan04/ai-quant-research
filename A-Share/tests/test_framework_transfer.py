from pathlib import Path
import sys
import itertools
import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fit_framework_transfer as fit
from run_framework_transfer import case_specs


def test_factorial_covers_every_model_and_controls_exactly_one_recipe():
    cfg = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1]
            / "config/close5d_framework_transfer_v23.yaml"
        ).read_text()
    )
    policies, design = case_specs(cfg, "factorial")
    assert len(policies) == len(design) == 144
    for model in cfg["stock_models"]:
        rows = [r for r in design if r["model"] == model]
        observed = {
            (r["defensive"], r["buffer"], r["inverse_volatility"], r["market"])
            for r in rows
        }
        assert observed == set(itertools.product((0, 1), repeat=4))
    for name, policy in policies.items():
        assert (
            policy["initial_cash_cny"] == 100000000
            and policy["sleeves"] == 5
            and policy["max_participation"] == 0.05
        )
    assert len(case_specs(cfg, "controllers")[0]) == 36
    assert len(case_specs(cfg, "stress")[0]) == 36


@pytest.mark.parametrize("method", ["ols", "ridge", "lasso", "elasticnet"])
def test_weighted_fit_worker_handles_solver_iteration_metadata_and_sealed_cache(
    tmp_path, monkeypatch, method
):
    rng = np.random.default_rng(42)
    train = rng.normal(size=(500, 4))
    test = rng.normal(size=(10, 4))
    y = train @ np.array([0.02, -0.01, 0.03, 0.005]) + rng.normal(0, 0.001, 500)
    for key, value in {
        "TRAIN": train,
        "TEST": test,
        "Y": y,
        "WEIGHTS": np.ones(500),
        "OUTPUT": tmp_path,
        "FINGERPRINT": {"fixture": "training-only"},
    }.items():
        monkeypatch.setattr(fit, key, value)
    name, path, audit = fit.fit_one(method)
    prediction = np.load(path)[method]
    assert (
        name == method and prediction.shape == (10,) and np.isfinite(prediction).all()
    )
    assert audit["warnings"] == []
    # Cached fits bind their cohort/config fingerprint, not just their file name.
    monkeypatch.setattr(fit, "FINGERPRINT", {"fixture": "changed"})
    with pytest.raises(AssertionError):
        fit.fit_one(method)


def test_shared_date_bootstrap_preserves_identical_strategy_differences():
    from analyze_framework_transfer import draw_sharpes

    x = np.random.default_rng(7).normal(0.001, 0.02, 181)
    observed, sampled = draw_sharpes(np.column_stack([x, x]), draws=50, block=60)
    np.testing.assert_allclose(sampled[:, 0], sampled[:, 1], atol=0, rtol=0)
    np.testing.assert_allclose(observed, x.mean() / x.std(ddof=1) * np.sqrt(252))
    with pytest.raises(ValueError):
        draw_sharpes(np.column_stack([x, x * np.nan]), draws=2)


def test_factorial_contrasts_recover_additive_effects_with_equal_family_weights():
    from analyze_framework_transfer import contrast_vectors, FACTORS

    families = {"large_family": ["a", "b"], "small_family": ["c"]}
    models = ["a", "b", "c"]
    rows, outcomes = [], []
    for model, multiplier in zip(models, [1, 3, 10]):
        for bits in itertools.product((0, 1), repeat=4):
            rows.append(
                dict(
                    strategy=f"{model}_{bits}",
                    model=model,
                    phase="factorial",
                    **dict(zip(FACTORS, bits)),
                )
            )
            outcomes.append(0.3 + multiplier * np.dot([1, 2, 3, 4], bits))
    design = pd.DataFrame(rows)
    per_model, overall, _ = contrast_vectors(design, models, families)
    outcomes = np.array(outcomes)
    for model, multiplier in zip(models, [1, 3, 10]):
        assert outcomes @ per_model[model, "full_package"] == pytest.approx(
            multiplier * 10
        )
        for j, effect in enumerate(FACTORS):
            assert outcomes @ per_model[model, effect] == pytest.approx(
                multiplier * (j + 1)
            )
    # (mean(1,3) + 10)/2 = 6: the four linear methods must not outweigh a family.
    assert outcomes @ overall["full_package"] == pytest.approx(60)
