"""Protect the research entry and unified report against obsolete publishers."""

import importlib
import sys
from pathlib import Path
import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from report_version import MARKER, legacy_publish_blocked


@pytest.mark.parametrize(
    "name",
    [
        "publish_market_allocation",
        "publish_portfolio_execution_v34",
        "publish_framework_review_v35",
        "publish_model_ensemble_v36",
        "publish_advanced_pipeline_v37",
        "publish_reserved_period_v38",
        "publish_invested_budget_v40",
        "publish_persistent_targets_v41",
        "publish_execution_counterfactual_v42",
        "publish_long_short_v43",
    ],
)
def test_old_renderers_preserve_new_report_without_loading_results(name):
    module = importlib.import_module(name)
    text = f"# Unified\n{MARKER}\nCurrent conclusions.\n"
    assert module.enrich_report(text) == text


def test_old_publication_guard(tmp_path):
    report = tmp_path / "PROJECT.md"
    report.write_text(MARKER + "\ncurrent")
    assert legacy_publish_blocked(tmp_path)
    assert report.read_text() == MARKER + "\ncurrent"


@pytest.mark.parametrize("phase", ["all", "fit"])
def test_current_entry_reuses_frozen_models_and_never_evaluates_holdout(
    tmp_path, monkeypatch, phase
):
    module = importlib.import_module("run_current_research")
    (tmp_path / "config").mkdir()
    (tmp_path / "config/current_research.yaml").write_text(
        yaml.safe_dump(
            dict(active_research_protocol="config/direction_execution_v44.yaml")
        )
    )
    (tmp_path / "config/direction_execution_v44.yaml").write_text(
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
            "research_direction_execution_v44.py",
            "analyze_direction_execution_v44.py",
            "audit_direction_prices_v44.py",
            "audit_direction_lineage_v44.py",
            "analyze_market_context_v44.py",
            "publish_direction_execution_v44.py",
        ]
