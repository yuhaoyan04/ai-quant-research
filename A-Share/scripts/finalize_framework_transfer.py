"""Publish a versioned evidence receipt; never alter older experiment releases."""

from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from run_framework_transfer import CONFIG


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    output = ROOT / cfg["output"]
    evidence = json.loads((output / "evidence.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    audit = json.loads((output / "audit.json").read_text())
    clocks = json.loads((output / "clock_audit.json").read_text())
    assert evidence["completed_cases"] == audit["runs"] == clocks["cases"] == 216
    assert protocol["config_sha256"] == sha256_file(CONFIG)
    assert protocol["design_sha256"] == sha256_file(output / "design.csv")
    assert evidence["protocol_sha256"] == sha256_file(output / "protocol.json")
    for phase in ["factorial", "controllers", "stress"]:
        digest = sha256_file(output / phase / "manifest.json")
        assert (
            digest == evidence["manifests"][phase] == clocks["phase_manifests"][phase]
        )
        assert (
            digest == audit["phase_manifests"][str((output / phase).relative_to(ROOT))]
        )
    for name, digest in evidence["files"].items():
        assert sha256_file(output / name) == digest
    previous = json.loads((output / "previous_report.json").read_text())
    assert sha256_file(output / "previous_report.md.gz") == previous["snapshot_sha256"]
    assert (
        hashlib.sha256(
            gzip.decompress((output / "previous_report.md.gz").read_bytes())
        ).hexdigest()
        == previous["uncompressed_sha256"]
    )
    report = (ROOT / "PROJECT.md").read_text()
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", report):
        if target.startswith(("http:", "https:", "#")):
            continue
        if target == str((output / "release.json").relative_to(ROOT)):
            continue
        assert (ROOT / target.split("#")[0]).exists(), target
    assert not re.search(r"\]\(https?://", report)
    test_path = output / "tests.txt"
    shutil.copyfile("/tmp/framework_transfer_v23_full_tests.log", test_path)
    last = test_path.read_text().splitlines()[-1]
    count = re.search(r"(\d+) passed", last)
    assert count and "failed" not in last
    versions = {
        name: importlib.metadata.version(name)
        for name in [
            "numpy",
            "pandas",
            "pyarrow",
            "scikit-learn",
            "xgboost-cpu",
            "scipy",
            "matplotlib",
            "PyYAML",
            "pytest",
            "threadpoolctl",
        ]
    }
    (output / "environment.json").write_text(
        json.dumps({"python": sys.version, "packages": versions}, indent=2) + "\n"
    )
    code = sorted(
        set(
            [
                *ROOT.glob("src/quant_research/**/*.py"),
                *ROOT.glob("scripts/*.py"),
                *ROOT.glob("tests/*.py"),
                CONFIG,
                ROOT / "requirements-dev.lock",
                ROOT / "pyproject.toml",
            ]
        )
    )
    source_hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in code}
    with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as archive:
        for path in code:
            archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
    (output / "source_snapshot.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n"
    )
    score_manifest = ROOT / cfg["scores"] / "manifest.json"
    fitted = json.loads(score_manifest.read_text())
    known_issue = {
        "source_panel": "data/processed/a_share_daily_20100104_20261125_v1",
        "source_panel_manifest_sha256": sha256_file(
            ROOT / "data/processed/a_share_daily_20100104_20261125_v1/manifest.json"
        ),
        "prepared_manifest_sha256": sha256_file(
            ROOT / "data/processed/a_share_close1d_seasoned_inputs_v1/manifest.json"
        ),
        "confirmed_repair_impact_manifest_sha256": sha256_file(
            ROOT
            / "data/processed/a_share_verified_daily_repair_impact_v1/manifest.json"
        ),
        "security": "sz.000018",
        "trade_date": "2013-06-21",
        "frozen_close": 9.92,
        "verified_repair_close": 10.03,
        "repair_integrated_into_current_primary_training_chain": False,
        "required_before_new_candidate_release": "Versioned upstream repair and full dependency rebuild/retraining/replay; do not overwrite historical baseline.",
    }
    (output / "known_data_version_issue.json").write_text(
        json.dumps(known_issue, indent=2) + "\n"
    )
    files = sorted(
        [
            *output.glob("*.csv"),
            *output.glob("*.json"),
            *output.glob("*.yaml"),
            *output.glob("*.parquet"),
            *output.glob("*.txt"),
            *output.glob("*.gz"),
            *output.glob("figures/*.png"),
        ]
    )
    artifact_hashes = {
        str(path.relative_to(output)): sha256_file(path)
        for path in files
        if path.name != "release.json"
    }
    receipt = {
        "protocol": cfg["protocol"],
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Historical cross-model system transfer evidence and reorganized single report; not a new deployment candidate or independent future validation.",
        "cases": 216,
        "models": 9,
        "families": 4,
        "sessions_per_case": 1212,
        "fills_checked": audit["fills_checked"],
        "orders_clock_checked": clocks["orders"],
        "tests_passed": int(count.group(1)),
        "report": {"path": "PROJECT.md", "sha256": sha256_file(ROOT / "PROJECT.md")},
        "readme_sha256": sha256_file(ROOT / "README.md"),
        "previous_report": previous,
        "config_sha256": sha256_file(CONFIG),
        "score_manifest_sha256": sha256_file(score_manifest),
        "source_snapshot": "source_snapshot.tar.gz",
        "source_provenance_note": {
            "fit_runner_sha256_recorded_at_run": fitted["runner_sha256"],
            "fit_runner_sha256_current": sha256_file(
                ROOT / "scripts/fit_framework_transfer.py"
            ),
            "difference": "Black formatting was applied after fitting; original training manifest and its digest are retained. Current formatted source is snapshotted and regression-tested; byte-for-byte executed source is not claimed.",
        },
        "holdout": {
            "new_2025plus_fitting_selection_or_performance_evaluation": False,
            "historical_pristine_lockbox_claim": False,
            "governance_sha256": sha256_file(ROOT / "config/research_governance.yaml"),
            "prior_historical_oos_repeatedly_inspected": "2021-01-01 through 2026-09-30",
        },
        "deployment_ready": False,
        "known_data_issue": "known_data_version_issue.json",
        "older_candidate_replaced": False,
        "older_778_replay_release_rewritten": False,
        "artifacts": artifact_hashes,
        "publisher_sha256": sha256_file(Path(__file__)),
    }
    (output / "release.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        {
            k: receipt[k]
            for k in [
                "cases",
                "fills_checked",
                "orders_clock_checked",
                "tests_passed",
                "deployment_ready",
            ]
        }
    )


if __name__ == "__main__":
    run()
