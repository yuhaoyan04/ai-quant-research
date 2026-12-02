"""Adversarial acceptance checks: broken clocks/lineage must fail closed."""

import copy
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from quant_research.research_review import (
    ReviewGate,
    digest,
    freeze_plan,
    review_verdict,
    validate_training_segments,
    verify_cached_bundle,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def receipt():
    return dict(
        holdout_accessed=False,
        training_segments=[
            dict(
                signal_start=f"{year}-01-01",
                signal_end_exclusive=f"{year+1}-01-01",
                training_cutoff_exclusive=f"{year}-01-01",
                last_label_known=f"{year-1}-12-20",
            )
            for year in [2020, 2021]
        ],
    )


def test_annual_roll_uses_signal_year_even_when_fill_year_changes():
    m = receipt()
    # A December signal must continue using the old model for a January fill.
    validate_training_segments(pd.to_datetime(["2020-12-31", "2021-01-04"]), m)
    m["training_segments"][0]["training_cutoff_exclusive"] = "2021-01-01"
    with pytest.raises(ValueError, match="future"):
        validate_training_segments(pd.to_datetime(["2020-12-31"]), m)


@pytest.mark.parametrize(
    "mutation",
    ["immature", "overlap", "hole", "empty", "holdout", "missing_declaration"],
)
def test_segment_attacks_are_rejected(mutation):
    m = receipt()
    dates = pd.to_datetime(["2020-12-31", "2021-01-04"])
    if mutation == "immature":
        m["training_segments"][0]["last_label_known"] = "2020-01-01"
    elif mutation == "overlap":
        m["training_segments"][0]["signal_end_exclusive"] = "2021-02-01"
    elif mutation == "hole":
        m["training_segments"][1]["signal_start"] = "2021-02-01"
    elif mutation == "empty":
        m["training_segments"] = []
    elif mutation == "holdout":
        dates = pd.to_datetime(["2025-01-02"])
    else:
        del m["holdout_accessed"]
    with pytest.raises(ValueError):
        validate_training_segments(dates, m)


def test_cached_forecast_change_and_path_escape_are_not_silently_reused(tmp_path):
    f = tmp_path / "prediction.parquet"
    f.write_bytes(b"frozen")
    m = dict(files={f.name: digest(f)})
    verify_cached_bundle(tmp_path, m)
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_cached_bundle(tmp_path, m)
    with pytest.raises(ValueError, match="escapes"):
        verify_cached_bundle(tmp_path, dict(files={"../outside": "bad"}))
    with pytest.raises(ValueError, match="nonempty"):
        verify_cached_bundle(tmp_path, dict(files={}))


def test_experiment_plan_cannot_be_overwritten_after_outcomes(tmp_path):
    path = tmp_path / "plan.json"
    plan = dict(primary="joint_cash", seed=42, holdout_accessed=False)
    first = freeze_plan(path, plan)
    assert freeze_plan(path, copy.deepcopy(plan)) == first
    with pytest.raises(ValueError, match="new version"):
        freeze_plan(path, {**plan, "primary": "best_seen"})
    assert json.loads(path.read_text()) == plan


def test_assumptions_do_not_become_production_passes():
    gates = [
        ReviewGate("cash", "PASS", "research", "reconciled"),
        ReviewGate(
            "PIT",
            "ASSUMPTION",
            "deployment",
            "vendor versions unavailable",
            "rebuild announcement snapshots",
        ),
    ]
    verdict = review_verdict(gates)
    assert verdict["research_execution_allowed"] and not verdict["deployment_approved"]
    gates.append(
        ReviewGate("purge", "FAIL", "research", "immature label", "rebuild split")
    )
    assert not review_verdict(gates)["research_execution_allowed"]
    with pytest.raises(ValueError, match="unique"):
        review_verdict([gates[0], gates[0]])
    with pytest.raises(ValueError, match="next action"):
        ReviewGate("queue", "OPEN", "deployment", "not calibrated")


def test_continuous_design_keeps_all_18_cases_and_wires_declared_shrinkage():
    from research_framework_review_v35 import design
    from research_portfolio_execution_v34 import CFG, design as design34

    policies, rows, _ = design()
    assert len(rows) == len(policies) == 18
    for p in policies.values():
        assert p["execution_cash_mode"] == "window_start"
        assert p["expire_window_orders"]
        if p.get("weighting") == "joint_cash_qp":
            assert p["qp_alpha_shrinkage"] == CFG["optimizer"]["alpha_shrinkage"]
            assert p["qp_market_shrinkage"] == CFG["optimizer"]["market_shrinkage"]
    original = CFG["optimizer"]["alpha_shrinkage"]
    try:
        CFG["optimizer"]["alpha_shrinkage"] = 0.123
        for row in design34(2020):
            if row["allocation"] != "reference":
                assert row["settings"]["qp_alpha_shrinkage"] == 0.123
    finally:
        CFG["optimizer"]["alpha_shrinkage"] = original


def test_fixed_hurdle_changes_sharpe_without_changing_reported_wealth():
    import numpy as np
    from analyze_framework_review_v35 import metrics

    r = np.array([0.01, -0.006, 0.002, -0.003, 0.005])
    base, excess = metrics(r, 7), metrics(r, 7, 0.02)
    expected_delta = np.sqrt(252) * ((1.02 ** (1 / 252)) - 1) / r.std(ddof=1)
    assert base["sharpe"] - excess["sharpe"] == pytest.approx(expected_delta)
    for key in ["cagr", "calmar", "max_drawdown"]:
        assert excess[key] == base[key]
    assert base["cagr"] == pytest.approx(np.prod(1 + r) ** (365.25 / 7) - 1)


def test_conditional_bootstrap_is_paired_reproducible_and_rejects_unaligned_returns():
    import numpy as np
    from analyze_framework_review_v35 import paired_interval

    r = np.array([0.01, -0.006, 0.002, -0.003, 0.005] * 6)
    np.testing.assert_array_equal(paired_interval(r, r, 5, 100, 42), [0, 0])
    first = paired_interval(r + 0.001, r, 5, 100, 42)
    np.testing.assert_array_equal(first, paired_interval(r + 0.001, r, 5, 100, 42))
    with pytest.raises(ValueError, match="aligned"):
        paired_interval(r, r[:-1], 5, 100, 42)


def test_year_slices_compound_without_resetting_new_year_returns():
    import numpy as np
    from analyze_framework_review_v35 import metrics

    # The January drawdown accrues against December NAV, not a fresh capital base.
    nav = np.array([100.0, 120.0, 108.0, 118.8])
    r = nav[1:] / nav[:-1] - 1
    assert np.prod(1 + r) == pytest.approx(1.188)
    assert metrics(r, 365)["max_drawdown"] == pytest.approx(0.1)
    np.testing.assert_allclose(np.prod(1 + r[:1]) * np.prod(1 + r[1:]), np.prod(1 + r))


def test_review_refuses_disabled_legacy_audit_assertions():
    from research_review_platform_v35 import require_review_runtime

    require_review_runtime(0)
    for level in [1, 2]:
        with pytest.raises(RuntimeError, match="assertions"):
            require_review_runtime(level)
