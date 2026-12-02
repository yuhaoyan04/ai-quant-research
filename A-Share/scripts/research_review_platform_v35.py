"""Audit -> registered continuous replay -> independent review -> one report."""

import subprocess
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from research_framework_review_v35 import P


def require_review_runtime(optimization_level=None):
    level = sys.flags.optimize if optimization_level is None else optimization_level
    if level != 0:
        raise RuntimeError(
            "Review must run without Python -O/PYTHONOPTIMIZE; legacy audit assertions are required"
        )


def run():
    require_review_runtime()
    for script in [
        "audit_framework_foundation_v35.py",
        "research_framework_review_v35.py",
        "analyze_framework_review_v35.py",
    ]:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True
        )
    junit = ROOT / "run_logs/framework_v35_pytest.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests", f"--junitxml={junit}"],
        cwd=ROOT,
        check=True,
    )
    suites = ET.parse(junit).getroot().iter("testsuite")
    counts = {k: 0 for k in ["tests", "failures", "errors", "skipped"]}
    for suite in suites:
        for k in counts:
            counts[k] += int(suite.attrib.get(k, 0))
    write_json(
        P / "tests.json",
        dict(
            **counts,
            junit_sha256=digest(junit),
            test_sources={
                str(p.relative_to(ROOT)): digest(p)
                for p in sorted((ROOT / "tests").glob("*.py"))
            },
        ),
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/publish_framework_review_v35.py")],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    run()
