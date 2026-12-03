"""Economic sign, budget, capacity and horizon accounting invariants."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portfolio_policy_v45 import economic_members, incremental_alpha, solve_sleeve


def solve(mu, old, *, cap=None, horizon=1, rho=1, cost=0.001, budget=0.198):
    n = len(mu)
    return solve_sleeve(
        np.array(mu),
        np.array(old),
        np.zeros(n),
        np.zeros(n),
        np.full(n, 0.0004),
        0.0002,
        np.full(n, cost),
        np.full(n, cost),
        np.zeros(n),
        budget=budget,
        upper=np.full(n, 0.198),
        capacity=cap,
        horizon=horizon,
        rho=rho,
    )


def test_alpha_terms_sum_to_holding_period_return_and_no_overlap():
    for rho in (0.0, 0.5, 1.0):
        a = incremental_alpha([0.01, -0.02], 5, rho)
        np.testing.assert_allclose(a.sum(axis=0), [0.01, -0.02])
        assert np.all(a[:, 0] >= 0)
    np.testing.assert_allclose(incremental_alpha([0.01], 1), [[0.01]])


def test_negative_relative_returns_cannot_reward_hiding_in_cash():
    for H in (1, 5):
        p = solve([-0.1, -0.2], [0.1, 0.098], horizon=H)
        assert p.status.startswith("solved")
        assert p.weights.sum() == pytest.approx(0.198, abs=2e-7)


def test_capacity_sets_attainable_budget_before_objective():
    p = solve([-0.1, -0.2], [0.0, 0.0], cap=[0.02, 0.03])
    np.testing.assert_allclose(p.weights, [0.02, 0.03], atol=2e-7)
    assert p.budget == pytest.approx(0.05)


def test_holdings_that_cannot_sell_are_preserved():
    p = solve([-0.1, 0.2], [0.15, 0.048], cap=[0.001, 0.2])
    assert p.weights[0] >= 0.149 - 2e-7
    assert p.weights.sum() == pytest.approx(0.198, abs=2e-7)


def test_costly_minor_improvement_keeps_current_position():
    p = solve([0.01, 0.0101], [0.198, 0.0], cost=0.01)
    assert p.weights[0] > 0.1979
    q = solve([0.01, 0.1], [0.198, 0.0], cost=0.0001)
    assert q.weights[1] > 0.19


def test_flat_five_period_and_single_period_agree_without_trades():
    a = solve([0.01, 0.009], [0.1, 0.098], horizon=1, cost=0.1)
    b = solve([0.01, 0.009], [0.1, 0.098], horizon=5, cost=0.1)
    np.testing.assert_allclose(a.weights, b.weights, atol=2e-6)


def test_equal_value_swap_requires_covering_both_sides_cost():
    params = dict(
        names=["old", "new"],
        old_names=["old"],
        beta=[0, 0],
        residual=[0, 0],
        portfolio_weights=[0.198, 0],
        portfolio_beta=0,
        market_variance=0,
        buy_cost=[0.001, 0.001],
        sell_cost=[0.001, 0.001],
        count=1,
        weight=0.198,
    )
    chosen, n = economic_members(mu=[0, 0.001], **params)
    assert chosen == ["old"] and n == 0
    chosen, n = economic_members(mu=[0, 0.01], **params)
    assert chosen == ["new"] and n == 1


def test_planner_never_reads_today_future_bar_and_rejects_future_forecast_source():
    from types import SimpleNamespace
    from datetime import date
    from plan_portfolio_v45 import plan
    from quant_research.intraday_backtest import load_settings

    class Row:
        decision_quote = 10.0
        pre_close = 10.0
        instrument_id = "sh.600000"
        forecast_low = 100000.0
        forecast_mean = 200000.0
        forecast_source = date(2023, 12, 29)

        @property
        def shares(self):
            raise AssertionError("Today future volume read")

        @property
        def amount(self):
            raise AssertionError("Today future amount read")

        @property
        def close(self):
            raise AssertionError("Today EOD close read")

    class Risk:
        def at(self, signal, names):
            n = len(names)
            return dict(
                source_date=np.datetime64(signal),
                beta=np.ones(n),
                residual=np.full(n, 0.0004),
                sigma=np.full(n, 0.02),
                adv=np.full(n, 1e8),
                market_variance=0.0002,
            )

    from direction_account_v44 import DirectionAccount

    a = DirectionAccount(
        load_settings(slippage="vwap_with_impact"), execution_mode="strict"
    )
    a.begin(date(2024, 1, 2))
    kwargs = dict(
        account=a,
        today={"sh.600000": Row()},
        marks={},
        ranked=["sh.600000"],
        old_names=[],
        active_targets={},
        all_targets=[{}] * 5,
        alpha={"sh.600000": 0.01},
        risk=Risk(),
        signal=date(2023, 12, 29),
        capital=1e8,
        spec=dict(policy="qp", capacity=True, horizon=5, decay=True),
        portfolio=dict(
            candidate_rank=400,
            stock_budget=0.99,
            sleeves=5,
            names=200,
            cost_multiplier=1.0,
            sleeve_name_limit_multiple=2.0,
            risk_aversion=4.0,
            capacity_participation=0.05,
        ),
        rho=0.8,
    )
    q, n, d, rows = plan(**kwargs)
    assert rows[0]["forecast_source"] < a.day and rows[0]["remaining_sessions"] == 5
    Row.forecast_source = a.day
    with pytest.raises(ValueError, match="Today volume"):
        plan(**kwargs)


def test_short_remaining_horizons_preserve_return_units():
    for H in range(1, 6):
        a = incremental_alpha([0.02, -0.01], H, 0.8)
        assert a.shape == (H, 2)
        np.testing.assert_allclose(a.sum(axis=0), [0.02, -0.01])


def test_lagged_volume_forecast_excludes_same_day_and_is_security_specific(
    tmp_path, monkeypatch
):
    import json
    import pandas as pd
    import prepare_portfolio_v45 as module
    from quant_research.research_review import digest

    folder = tmp_path / "data/processed/a_share_invested_budget_v39/fold_2020/market"
    folder.mkdir(parents=True)
    dates = pd.bdate_range("2020-01-02", periods=7)
    rows = [
        dict(security_id=sid, trade_date=day, shares=(i + 1) * scale, trades_valid=True)
        for sid, scale in [("A", 100), ("B", 10000)]
        for i, day in enumerate(dates)
    ]
    source = folder / "market.parquet"
    pd.DataFrame(rows).to_parquet(source, index=False)
    (folder / "manifest.json").write_text(
        json.dumps({"files": {"market.parquet": digest(source)}})
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "P", tmp_path / "output")
    module.liquidity("fold_2020")
    frame = pd.read_parquet(tmp_path / "output/inputs/fold_2020/liquidity.parquet")
    r = frame.loc[frame.security_id.eq("A") & frame.trade_date.eq(dates[5])].iloc[0]
    assert r.forecast_mean == pytest.approx(300)
    assert r.forecast_low == pytest.approx(180)
    assert r.forecast_source == dates[4]
    assert frame.loc[
        frame.security_id.eq("B") & frame.trade_date.eq(dates[5]), "forecast_mean"
    ].iloc[0] == pytest.approx(30000)


@pytest.mark.parametrize("phase", ["all", "fit"])
def test_portfolio_study_entry_has_no_training_or_reserved_evaluation(
    tmp_path, monkeypatch, phase
):
    import yaml
    import run_current_research as module

    (tmp_path / "config").mkdir()
    (tmp_path / "config/current_research.yaml").write_text(
        yaml.safe_dump(
            dict(active_research_protocol="config/portfolio_decisions_v45.yaml")
        )
    )
    (tmp_path / "config/portfolio_decisions_v45.yaml").write_text(
        yaml.safe_dump(
            dict(research_end_exclusive="2025-01-01", holdout_accessed=False)
        )
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_current_research.py", "--phase", phase])
    calls = []
    monkeypatch.setattr(
        module.subprocess, "run", lambda cmd, **kw: calls.append(Path(cmd[1]).name)
    )
    if phase == "fit":
        with pytest.raises(SystemExit):
            module.main()
        assert not calls
    else:
        module.main()
        assert calls == [
            "prepare_portfolio_v45.py",
            "prepare_frequency_control_v45.py",
            "research_portfolio_decisions_v45.py",
            "research_frequency_control_v45.py",
            "research_rank_tie_control_v45.py",
            "analyze_portfolio_decisions_v45.py",
            "audit_portfolio_prices_v45.py",
            "audit_portfolio_lineage_v45.py",
            "analyze_frequency_control_v45.py",
            "analyze_rank_tie_control_v45.py",
            "audit_all_portfolio_prices_v45.py",
            "diagnose_portfolio_calibration_v45.py",
            "evaluate_portfolio_uncertainty_v45.py",
            "publish_portfolio_decisions_v45.py",
        ]


def test_single_period_and_multiperiod_match_analytic_frictionless_weights():
    # Solve two assets analytically: mu gap / (lambda * 5 days * variance).
    expected = np.array(
        [
            (0.198 + 0.0001 / (4 * 5 * 0.0004)) / 2,
            (0.198 - 0.0001 / (4 * 5 * 0.0004)) / 2,
        ]
    )
    for H in (1, 5):
        p = solve([0.0101, 0.01], [0.099, 0.099], cost=0, horizon=H)
        assert p.status.startswith("solved")
        np.testing.assert_allclose(p.weights, expected, atol=2e-6)


def test_direction_report_cannot_overwrite_integrated_portfolio_study(
    tmp_path, monkeypatch
):
    import publish_direction_execution_v44 as old

    text = "# Unified\n<!-- portfolio-study: v45 -->\nCurrent findings."
    (tmp_path / "PROJECT.md").write_text(text)
    monkeypatch.setattr(old, "ROOT", tmp_path)
    old.publish()
    assert (tmp_path / "PROJECT.md").read_text() == text


def test_portfolio_report_rejects_misaligned_tables():
    from publish_portfolio_decisions_v45 import table

    with pytest.raises(AssertionError):
        table(["one", "two"], [["only one"]])


def test_paired_uncertainty_identical_paths_have_zero_delta():
    from evaluate_portfolio_uncertainty_v45 import paired_interval

    r = np.sin(np.arange(80)) * 0.01 + 0.0005
    a = paired_interval(r, r, draws=40)
    assert a == dict(observed_delta_sharpe=0.0, lower95=0.0, upper95=0.0)


def test_paired_uncertainty_rejects_misaligned_paths():
    from evaluate_portfolio_uncertainty_v45 import paired_interval

    with pytest.raises(ValueError):
        paired_interval(np.arange(20), np.arange(19), draws=40)


def test_economic_vacancy_ties_preserve_existing_model_ranking():
    from research_rank_tie_control_v45 import ranked_tie_members

    kwargs = dict(
        names=["Z_high_rank", "A_low_rank"],
        old_names=[],
        mu=[0.01, 0.01],
        beta=[0, 0],
        residual=[0, 0],
        portfolio_weights=[0, 0],
        portfolio_beta=0,
        market_variance=0,
        buy_cost=[0.001, 0.001],
        sell_cost=[0.001, 0.001],
        count=1,
        weight=0.198,
    )
    assert economic_members(**kwargs)[0] == ["A_low_rank"]
    assert ranked_tie_members(**kwargs)[0] == ["Z_high_rank"]


def test_economic_tie_correction_keeps_distinct_return_arithmetic_unchanged():
    from research_rank_tie_control_v45 import ranked_tie_members

    kwargs = dict(
        names=["Z", "A", "C"],
        old_names=["C"],
        mu=[0.01, 0.02, 0],
        beta=[0.8, 1.1, 1.0],
        residual=[0.0004] * 3,
        portfolio_weights=[0, 0, 0.198],
        portfolio_beta=0.198,
        market_variance=0.0002,
        buy_cost=[0.001] * 3,
        sell_cost=[0.001] * 3,
        count=1,
        weight=0.198,
    )
    assert ranked_tie_members(**kwargs) == economic_members(**kwargs)
