"""Build, audit, select and publish the raw candidate library; no Y or model fitting."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import yaml
from quant_research.ingest import ROOT

P = ROOT / "data/processed/a_share_factor_library_v29"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["all", "data", "audit", "select", "tests", "report", "release"],
        default="all",
    )
    a = parser.parse_args()
    if (P / "release.json").exists():
        from finalize_rich_factor_library import verify

        verify()
        print("Published v29 verified. New settings require a new version.")
        return

    def run(script, *args):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
            cwd=ROOT,
            check=True,
        )

    for phase in ["data", "audit", "select", "tests", "report", "release"]:
        if a.phase not in ("all", phase):
            continue
        if phase == "data":
            run("probe_factor_financial_source.py")
            run("build_rich_factor_library.py")
            run("annotate_factor_library_clocks.py")
        elif phase == "audit":
            run("audit_rich_factor_library.py")
        elif phase == "select":
            run("select_rich_factor_pool.py")
            config = yaml.safe_load(
                (ROOT / "config/rich_factor_library_v29.yaml").read_text()
            )
            for name, families in config["presets"].items():
                if families:
                    run(
                        "select_rich_factor_pool.py",
                        "--families",
                        *families,
                        "--output",
                        P / "selections" / f"{name}.yaml",
                    )
            run(
                "select_rich_factor_pool.py",
                "--no-correlation-pruning",
                "--output",
                P / "selections/coverage_only.yaml",
            )
            run("select_rich_factor_pool.py", "--audit-only")
        elif phase == "tests":
            P.mkdir(parents=True, exist_ok=True)
            with (P / "tests.txt").open("w") as file:
                subprocess.run(
                    [sys.executable, "-m", "pytest", "-q"],
                    cwd=ROOT,
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        elif phase == "report":
            run("publish_rich_factor_library.py")
        elif phase == "release":
            run("finalize_rich_factor_library.py")


if __name__ == "__main__":
    main()
