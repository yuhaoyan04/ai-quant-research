"""Fit and replay registered advanced candidates, audit all, test and publish."""

import subprocess
import sys
import xml.etree.ElementTree as ET
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from research_advanced_pipeline_v37 import P
from research_review_platform_v35 import require_review_runtime


def run():
    require_review_runtime()
    for name in [
        "research_advanced_pipeline_v37.py",
        "diagnose_advanced_pipeline_v37.py",
        "research_return_units_v37.py",
        "analyze_advanced_pipeline_v37.py",
        "analyze_return_units_v37.py",
        "diagnose_risk_forecasts_v37.py",
        "research_common_risk_v37.py",
        "analyze_common_risk_v37.py",
    ]:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / name)], cwd=ROOT, check=True
        )
    junit = ROOT / "run_logs/advanced_v37_pytest.xml"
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
        [sys.executable, str(ROOT / "scripts/publish_advanced_pipeline_v37.py")],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    run()
