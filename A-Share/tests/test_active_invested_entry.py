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


def test_actual_entitlement_report_does_not_dispatch_superseded_proxy_replay(
    tmp_path, monkeypatch
):
    setup_config(tmp_path, monkeypatch)
    current = dict(
        active_research_protocol="config/end_to_end_v55.yaml",
        report_publisher="scripts/publish_physical_progress_v56.py",
    )
    (tmp_path / "config/current_research.yaml").write_text(yaml.safe_dump(current))
    (tmp_path / "config/end_to_end_v55.yaml").write_text(
        yaml.safe_dump(
            dict(
                evaluation=dict(last="2024-12-31", holdout_start_exclusive="2025-01-01")
            )
        )
    )
    monkeypatch.setattr(sys, "argv", ["run_current_research.py", "--phase", "analysis"])
    calls = []
    monkeypatch.setattr(
        entry.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw))
    )
    entry.main()
    assert [Path(c[0][1]).name for c in calls] == [
        "publish_physical_progress_v56.py",
        "render_report_html.js",
    ]
    assert all(c[1]["check"] and c[1]["cwd"] == tmp_path for c in calls)


@pytest.mark.parametrize("phase", ["all", "fit", "execution"])
def test_pending_market_data_revision_blocks_stale_new_experiments(tmp_path, monkeypatch, phase):
    setup_config(tmp_path, monkeypatch)
    (tmp_path / "config/current_research.yaml").write_text(yaml.safe_dump(dict(
        pending_data_revision=dict(required=True, entry="scripts/run_action_review_v59.py"))))
    monkeypatch.setattr(sys, "argv", ["run_current_research.py", "--phase", phase])
    monkeypatch.setattr(entry.subprocess, "run", lambda *a, **kw: pytest.fail("Stale models dispatched"))
    with pytest.raises(RuntimeError, match="full cross-section/model rebuilding"):
        entry.main()


@pytest.mark.parametrize("phase,stage", [("data","all"),("audit","audit"),("analysis","report")])
def test_pending_revision_allows_data_repair_and_audit(tmp_path, monkeypatch, phase, stage):
    setup_config(tmp_path, monkeypatch)
    (tmp_path / "config/current_research.yaml").write_text(yaml.safe_dump(dict(
        pending_data_revision=dict(required=True, entry="scripts/run_action_review_v59.py"))))
    monkeypatch.setattr(sys, "argv", ["run_current_research.py", "--phase", phase])
    calls=[]
    monkeypatch.setattr(entry.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    entry.main()
    assert len(calls)==1 and Path(calls[0][1]).name=="run_action_review_v59.py"
    assert calls[0][-2:]==["--phase",stage]


def test_promoted_repair_cannot_fall_back_to_superseded_data_or_models(tmp_path, monkeypatch):
    setup_config(tmp_path, monkeypatch)
    (tmp_path / "config/current_research.yaml").write_text(yaml.safe_dump(dict(
        active_research_protocol="config/end_to_end_v60.yaml")))
    (tmp_path / "config/end_to_end_v60.yaml").write_text(yaml.safe_dump(dict(
        evaluation=dict(last="2024-12-31", holdout_start_exclusive="2025-01-01"))))
    monkeypatch.setattr(sys,"argv",["run_current_research.py","--phase","all","--workers","12"])
    calls=[]
    monkeypatch.setattr(entry.subprocess,"run",lambda cmd,**kw:calls.append(cmd))
    entry.main()
    assert len(calls)==1 and Path(calls[0][1]).name=="run_final_research_v60.py"
    assert calls[0][-4:]==["--phase","all","--workers","12"]


def test_promoted_repair_still_refuses_a_protocol_that_opens_reserved_outcomes(tmp_path, monkeypatch):
    setup_config(tmp_path, monkeypatch)
    (tmp_path / "config/current_research.yaml").write_text(yaml.safe_dump(dict(
        active_research_protocol="config/end_to_end_v60.yaml")))
    (tmp_path / "config/end_to_end_v60.yaml").write_text(yaml.safe_dump(dict(
        evaluation=dict(last="2025-12-31", holdout_start_exclusive="2025-01-01"))))
    monkeypatch.setattr(sys,"argv",["run_current_research.py","--phase","analysis"])
    monkeypatch.setattr(entry.subprocess,"run",lambda *a,**kw:pytest.fail("Reserved outcomes dispatched"))
    with pytest.raises(ValueError,match="sealed period"):
        entry.main()
