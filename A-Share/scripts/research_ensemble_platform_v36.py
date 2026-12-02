"""Registered model mixing, all replays, independent audit and one report."""

import subprocess
import sys
import xml.etree.ElementTree as ET

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from research_model_ensemble_v36 import P
from research_review_platform_v35 import require_review_runtime


def run():
    require_review_runtime()
    for script in [
        "research_model_ensemble_v36.py",
        "analyze_model_ensemble_v36.py",
        "audit_ensemble_metrics_v36.py",
    ]:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True
        )
    junit = ROOT / "run_logs/ensemble_v36_pytest.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests", f"--junitxml={junit}"],
        cwd=ROOT,
        check=True,
    )
    counts = {k: 0 for k in ["tests", "failures", "errors", "skipped"]}
    for suite in ET.parse(junit).getroot().iter("testsuite"):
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
        [sys.executable, str(ROOT / "scripts/publish_model_ensemble_v36.py")],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    run()
