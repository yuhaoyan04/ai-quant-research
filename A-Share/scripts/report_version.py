"""Protect the unified report from obsolete append-only publishers."""

from pathlib import Path
import re

MARKER = "<!-- report: unified_v44 -->"


def is_unified_report(text):
    return (
        MARKER in text
        or re.search(r"<!-- end-to-end-study: v\d+ -->", text) is not None
    )


def legacy_publish_blocked(root):
    report = Path(root) / "PROJECT.md"
    if report.exists() and is_unified_report(report.read_text()):
        print(
            "Unified report active; use the report publisher in config/current_research.yaml"
        )
        return True
    return False
