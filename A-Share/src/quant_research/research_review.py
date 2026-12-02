"""Fail-closed research clocks, immutable plans and evidence-based review gates.

These are local reproducibility controls, not a filesystem security boundary.
Research evidence can pass while production-readiness remains unapproved.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.research_boundary import assert_research_dates


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_file(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"Artifact changed or has no checksum: {path}")


def validate_training_segments(dates, manifest):
    """Every signal uses exactly one model fitted on strictly earlier outcomes."""
    dates = pd.DatetimeIndex(dates)
    assert_research_dates(dates)
    if manifest.get("holdout_accessed", True):
        raise ValueError("Missing or unsafe holdout declaration")
    if not len(dates):
        raise ValueError("Empty forecast dates")
    segments = manifest.get("training_segments")
    if segments is None:
        cutoff = pd.Timestamp(manifest["training_cutoff_exclusive"])
        known = pd.Timestamp(manifest["last_label_known"])
        if pd.isna(known) or not known < cutoff <= dates.min():
            raise ValueError("Forecast uses an immature or future model")
        return
    if not segments:
        raise ValueError("Empty model segment receipt")
    covered = np.zeros(len(dates), dtype=int)
    previous_end = None
    for segment in segments:
        start = pd.Timestamp(segment["signal_start"])
        end = pd.Timestamp(segment["signal_end_exclusive"])
        cutoff = pd.Timestamp(segment["training_cutoff_exclusive"])
        known = pd.Timestamp(segment["last_label_known"])
        if not known < cutoff <= start < end <= pd.Timestamp("2025-01-01"):
            raise ValueError("Model segment has immature/future training labels")
        if previous_end is not None and start < previous_end:
            raise ValueError("Overlapping or unordered model segments")
        covered += ((dates >= start) & (dates < end)).astype(int)
        previous_end = end
    if not (covered == 1).all():
        raise ValueError("Model segments must cover every signal exactly once")


def freeze_plan(path, plan):
    """Create before outcomes; a changed plan requires a new experiment path."""
    path = Path(path)
    payload = json.dumps(plan, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError:
        if path.read_text() != payload:
            raise ValueError("Frozen experiment plan changed; create a new version")
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_cached_bundle(root, receipt):
    root = Path(root).resolve()
    if not receipt.get("files"):
        raise ValueError("An existing result needs a nonempty file receipt")
    for name, expected in receipt["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Artifact escapes the declared bundle")
        checked_file(path, expected)


@dataclass(frozen=True)
class ReviewGate:
    name: str
    status: str
    scope: str
    evidence: str
    next_action: str = ""

    def __post_init__(self):
        if self.status not in {"PASS", "FAIL", "ASSUMPTION", "OPEN"}:
            raise ValueError("Unknown review status")
        if self.scope not in {"research", "deployment"} or not self.evidence.strip():
            raise ValueError("Every gate needs an explicit scope and evidence")
        if self.status != "PASS" and not self.next_action.strip():
            raise ValueError("Unresolved gates need a concrete next action")


def review_verdict(gates):
    gates = list(gates)
    if not gates or len({g.name for g in gates}) != len(gates):
        raise ValueError("Review requires nonempty, unique gates")
    research_failures = [
        g.name for g in gates if g.scope == "research" and g.status == "FAIL"
    ]
    unresolved = [g.name for g in gates if g.status != "PASS"]
    return {
        "research_execution_allowed": not research_failures,
        "deployment_approved": not unresolved,
        "research_failures": research_failures,
        "unresolved": unresolved,
        "gates": [asdict(g) for g in gates],
    }
