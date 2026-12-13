import json
import pytest
from index_research.governance import require_development, run_once


def test_reserved_history_cannot_be_opened_by_development_default():
    require_development("2024-12-31")
    with pytest.raises(PermissionError):
        require_development("2025-01-02")


def test_failed_attempt_remains_consumed(tmp_path):
    file = tmp_path / "run.json"

    def fail():
        raise RuntimeError("failed")

    with pytest.raises(RuntimeError):
        run_once(file, fail)
    assert json.loads(file.read_text())["status"] == "failed"
    with pytest.raises(FileExistsError):
        run_once(file, lambda: 1)
