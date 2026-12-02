"""The current entry must run the corrected portfolio instead of frozen v32."""

import sys
import yaml
import pytest
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "active_entry",
    Path(__file__).resolve().parents[1] / "scripts/run_current_research.py",
)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def setup_config(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/current_research.yaml").write_text(
        yaml.safe_dump(
            dict(
                version="final_multifold_v32",
                active_research_protocol="config/persistent_targets_v41.yaml",
            )
        )
    )
    (tmp_path / "config/persistent_targets_v41.yaml").write_text(
        yaml.safe_dump(
            dict(research_end_exclusive="2025-01-01", holdout_accessed=False)
        )
    )
    monkeypatch.setattr(entry, "ROOT", tmp_path)


def test_active_all_dispatches_only_corrected_historical_portfolio(
    tmp_path, monkeypatch
):
    setup_config(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run_current_research.py", "--phase", "all"])
    calls = []
    monkeypatch.setattr(
        entry.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw))
    )
    entry.main()
    assert [c[0][1].split("/")[-1] for c in calls] == [
        "research_persistent_targets_v41.py",
        "analyze_persistent_targets_v41.py",
        "publish_persistent_targets_v41.py",
    ]
    assert all(c[1]["check"] and c[1]["cwd"] == tmp_path for c in calls)


def test_active_entry_cannot_silently_retrain_or_revert_to_old_cash(
    tmp_path, monkeypatch
):
    setup_config(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run_current_research.py", "--phase", "fit"])
    monkeypatch.setattr(
        entry.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected training")
    )
    with pytest.raises(SystemExit) as e:
        entry.main()
    assert e.value.code == 2
