"""Ordered, resumable portfolio/execution study; no held-out phase exists."""

import subprocess
import sys
from quant_research.ingest import ROOT


def main():
    for script in [
        "build_portfolio_risk_v34.py",
        "research_portfolio_execution_v34.py",
        "run_portfolio_solver_retry_v34.py",
        "analyze_portfolio_execution_v34.py",
        "research_portfolio_ablation_v34.py",
        "research_constant_market_v34.py",
        "analyze_portfolio_attribution_v34.py",
        "publish_portfolio_execution_v34.py",
    ]:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True
        )


if __name__ == "__main__":
    main()
