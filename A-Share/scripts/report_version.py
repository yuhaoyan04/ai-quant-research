"""Protect the unified report from obsolete append-only publishers."""

from pathlib import Path

MARKER = "<!-- report: unified_v44 -->"


def is_unified_report(text):
    return MARKER in text


def legacy_publish_blocked(root):
    report = Path(root) / "PROJECT.md"
    if report.exists() and is_unified_report(report.read_text()):
        print("Unified report active; use publish_direction_execution_v44.py")
        return True
    return False
