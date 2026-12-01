"""Operational tests for the new direct-weight and temporal-window paths."""

from datetime import date
from decimal import Decimal
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_close1d_research_replay as replay
from run_final_multifold import design
from quant_research.close1d_allocation import PortfolioPolicy, read_portfolios
from quant_research.close1d_sleeves import SleeveBook
from quant_research.close5d_optimizer import CandidateScores, window_liquidity
from quant_research.listing_status import ListingRestrictions


def test_direct_weights_preserve_unfilled_slot_cash(monkeypatch):
    book = SleeveBook(Decimal("20000"), 2)
    policy = PortfolioPolicy(
        "signal", top_k=4, sleeves=2, weighting="positive_raw", output_transform="raw"
    )
    scores = CandidateScores(
        pd.Index(["a", "b"]), np.array([[3.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    )
    today = {
        n: SimpleNamespace(decision_quote=10.0, pre_close=10.0) for n in ["a", "b"]
    }
    monkeypatch.setattr(replay, "select_portfolio", lambda *args, **kwargs: ["a", "b"])
    monkeypatch.setattr(
        replay, "planned_members", lambda *args, **kwargs: (4, ["a", "b"], None)
    )
    desired, _ = replay.rolling_targets(
        book,
        SimpleNamespace(positions={}, prices={}),
        0,
        ["a", "b"],
        policy,
        (Decimal(".25"),) * 4,
        today,
        {},
        ListingRestrictions(frozenset()),
        None,
        scores=scores,
    )
    assert desired[0] == {
        "a": 375,
        "b": 125,
    }  # 50% invested, not a hidden normalization to full exposure.


def test_direct_portfolios_allow_same_buffers_and_reject_mismatched_transform(tmp_path):
    p = tmp_path / "p.yaml"
    config = {
        "test": dict(
            source="source",
            sleeves=5,
            top_k=40,
            exit_rank=100,
            adaptive_min=40,
            weight_band=0.4,
            overlap_rank_bonus=120,
            weighting="positive_raw",
            output_transform="raw",
        )
    }
    p.write_text(yaml.safe_dump(config))
    assert read_portfolios(p, {"source"}, 100)["test"].weighting == "positive_raw"
    config["test"]["output_transform"] = "rank"
    p.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        read_portfolios(p, {"source"}, 100)


def test_five_split_design_keeps_execution_common():
    for year in range(2020, 2025):
        rows = design(year)
        assert len(rows) == 19 and len({r["strategy"] for r in rows}) == 19
        assert sum(r["variant"] == "framework" for r in rows) == 12
        for r in rows:
            assert (
                not {"max_participation", "fee_scope", "half_spread_tick_floor"}
                & r["settings"].keys()
            )


def test_planning_history_uses_past_window_and_keeps_pretest_warmup():
    days = pd.bdate_range("2020-12-01", periods=30)
    f = pd.DataFrame(
        {
            "trade_date": days,
            "security_id": "a",
            "trades_valid": True,
            "amount": np.r_[np.full(20, 100.0), np.full(10, 1e9)],
        }
    )
    history = window_liquidity(f)
    before = history.amounts(days[19].date(), ["a"])[0]
    assert before == 100.0
    # Future observations cannot alter a plan at the first evaluation date.
    f.loc[f.trade_date > days[19], "amount"] = 2e9
    assert window_liquidity(f).amounts(days[19].date(), ["a"])[0] == before


def test_stitched_controller_checks_every_segment_not_only_final_cutoff(tmp_path):
    import json
    from quant_research.close5d_risk_controls import external_exposures
    from quant_research.experiment_registry import sha256_file

    pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2020-01-02", "2021-01-04"]),
            "external_ridge": [0.5, 0.6],
        }
    ).to_parquet(tmp_path / "exposures.parquet", index=False)
    segments = [
        dict(
            signal_start=f"{y}-01-01",
            signal_end_exclusive=f"{y+1}-01-01",
            training_cutoff_exclusive=f"{y}-01-01",
            last_label_known=f"{y-1}-12-31",
        )
        for y in [2020, 2021]
    ]
    m = dict(
        holdout_accessed=False,
        research_end_exclusive="2025-01-01",
        last_label_known="2020-12-31",
        training_cutoff_exclusive="2021-01-01",
        training_segments=segments,
        exposure=dict(
            path="exposures.parquet", sha256=sha256_file(tmp_path / "exposures.parquet")
        ),
    )
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m))
    external_exposures(tmp_path, date(2024, 12, 31))
    segments[0]["last_label_known"] = "2020-02-01"
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="future"):
        external_exposures(tmp_path, date(2024, 12, 31))
    segments[0]["last_label_known"] = "2019-12-31"
    segments[0]["signal_end_exclusive"] = "2022-01-01"
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="once"):
        external_exposures(tmp_path, date(2024, 12, 31))


def test_postfit_compatibility_never_accepts_changed_training_algorithm():
    from fit_final_multifold import same_training_code

    original = "def jobs():\n return [1]\ndef fit_one(x):\n return x + 1\ndef controller(x):\n return x\n"
    assert same_training_code(
        original,
        original.replace(
            "def controller(x):\n return x", "def controller(x):\n return str(x)"
        ),
    )
    assert not same_training_code(
        original, original.replace("return x + 1", "return x + 2")
    )
