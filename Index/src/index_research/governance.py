"""Explicit development boundary and atomic run claims for future research."""

from pathlib import Path
import json


def require_development(end_date):
    if str(end_date) >= "2025-01-01":
        raise PermissionError(
            "2025–2026 historical evaluation is already consumed; this distribution does not authorize tuning or replay on it"
        )


def run_once(path, callback):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump({"status": "claimed"}, f)
    try:
        result = callback()
    except BaseException:
        path.write_text(json.dumps({"status": "failed", "retry_allowed": False}) + "\n")
        raise
    path.write_text(json.dumps({"status": "completed", "retry_allowed": False}) + "\n")
    return result
