"""Reproduce the dated-action repair candidate without fitting stale models."""

import argparse
import os
import subprocess
import sys

from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "build", "audit", "report", "all"), default="all")
    args = parser.parse_args()
    require_sealed_research_policy({})
    stages = dict(
        collect=["collect_truncated_daily_v59.py", "collect_action_dates_v59.py"],
        build=["rebuild_daily_patch_v59.py", "review_action_dates_v59.py"],
        audit=["audit_daily_patch_v59.py", "audit_action_precision_v59.py"],
        report=["publish_action_review_v59.py"],
    )
    selected = list(stages) if args.phase == "all" else [args.phase]
    for phase in selected:
        for script in stages[phase]:
            subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)
        if phase == "report":
            subprocess.run(["node", str(ROOT / "scripts/render_report_html.js"),
                os.environ.get("QUANT_REPORT_NODE_MODULES", "/tmp/quant-report-math/node_modules")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
