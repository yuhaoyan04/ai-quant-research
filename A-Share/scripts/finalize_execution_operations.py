"""Publish execution evidence, current report and code without rewriting older releases."""

from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import importlib.metadata
import json
import re
import shutil
import sys
import tarfile
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import require_sealed_research_policy

P = ROOT / "data/processed/a_share_execution_spread_v26"
OLD = ROOT / "data/processed/a_share_execution_operations_v25"
CFG = ROOT / "config/execution_spread_v26.yaml"


def run():
    cfg = yaml.safe_load(CFG.read_text())
    require_sealed_research_policy(cfg)
    receipts = [json.loads((p / "audit.json").read_text()) for p in [OLD, P]]
    assert sum(r["cases"] for r in receipts) == 72
    for path, audit in zip([OLD, P], receipts):
        assert audit["manifest_sha256"] == sha256_file(path / "runs/manifest.json")
        source = json.loads((path / "runs/manifest.json").read_text())
        assert not source["holdout_accessed"] and source["last_mark"] == "2024-12-31"
        assert audit["prior_version_control_cases_verified_exactly"] == 9
        protocol = json.loads((path / "protocol.json").read_text())
        assert audit["config_sha256"] == protocol["config_sha256"]
    assert json.loads((P / "runs/manifest.json").read_text())[
        "runner_sha256"
    ] == sha256_file(ROOT / "scripts/run_close1d_research_replay.py")
    parent = (
        ROOT / "data/processed/a_share_framework_transfer_repaired_v24/release.json"
    )
    previous = json.loads(parent.read_text())
    assert (
        hashlib.sha256(
            gzip.decompress((OLD / "previous_report.md.gz").read_bytes())
        ).hexdigest()
        == previous["report"]["sha256"]
    )
    shutil.copyfile("/tmp/execution_v26_full_tests.log", P / "tests.txt")
    tests = re.search(r"(\d+) passed", (P / "tests.txt").read_text().splitlines()[-1])
    assert tests
    report = (ROOT / "PROJECT.md").read_text()
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", report):
        if not target.startswith(("http:", "https:", "#")) and not target.endswith(
            "execution_spread_v26/release.json"
        ):
            assert (ROOT / target.split("#")[0]).exists(), target
    assert not [c for c in report if ord(c) < 32 and c not in "\n\t"]
    env = {
        "python": sys.version,
        "packages": {
            n: importlib.metadata.version(n)
            for n in [
                "numpy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "xgboost-cpu",
                "matplotlib",
                "PyYAML",
                "pytest",
            ]
        },
    }
    (P / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    source = sorted(
        set(
            [
                *ROOT.glob("src/quant_research/**/*.py"),
                *ROOT.glob("scripts/*.py"),
                *ROOT.glob("tests/*.py"),
                CFG,
                ROOT / "config/execution_operations_v25.yaml",
                ROOT / "config/current_research.yaml",
                ROOT / "config/research_access_policy.yaml",
                ROOT / "requirements-dev.lock",
                ROOT / "pyproject.toml",
            ]
        )
    )
    with tarfile.open(P / "source_snapshot.tar.gz", "w:gz") as archive:
        for file in source:
            archive.add(file, arcname=file.relative_to(ROOT), recursive=False)
    (P / "source_snapshot.json").write_text(
        json.dumps({str(f.relative_to(ROOT)): sha256_file(f) for f in source}, indent=2)
        + "\n"
    )
    files = sorted(
        [
            *P.glob("*.csv"),
            *P.glob("*.json"),
            *P.glob("*.yaml"),
            *P.glob("*.parquet"),
            *P.glob("*.gz"),
            *P.glob("*.txt"),
            *P.glob("figures/*.png"),
        ]
    )
    old_files = sorted(
        [
            *OLD.glob("*.csv"),
            *OLD.glob("*.json"),
            *OLD.glob("*.yaml"),
            *OLD.glob("*.parquet"),
            *OLD.glob("figures/*.png"),
        ]
    )
    receipt = {
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Execution-contract refinement and section-by-section report review; repaired training data and forecasts unchanged.",
        "cases": 72,
        "stock_models": 9,
        "sessions_per_case": 1212,
        "fills_checked": sum(r["fills"] for r in receipts),
        "orders_checked": sum(r["orders"] for r in receipts),
        "lifecycle_events_checked": sum(r["lifecycle_events"] for r in receipts),
        "tests_passed": int(tests.group(1)),
        "recommended_default": "half_tick",
        "selection_rule": cfg["selection_reason"],
        "report": {"path": "PROJECT.md", "sha256": sha256_file(ROOT / "PROJECT.md")},
        "readme_sha256": sha256_file(ROOT / "README.md"),
        "config_sha256": sha256_file(CFG),
        "current_pointer_sha256": sha256_file(ROOT / "config/current_research.yaml"),
        "policy_sha256": sha256_file(ROOT / "config/research_access_policy.yaml"),
        "parent_repaired_framework_release_sha256": sha256_file(parent),
        "forecast_manifest_sha256": sha256_file(
            ROOT
            / "data/processed/a_share_framework_transfer_scores_repaired_v24/manifest.json"
        ),
        "v25_control_source_note": "The optional tick-floor setting was introduced after v25. V26 zero-floor controls reproduce all five v25 reference ledgers exactly for nine models; historical v25 manifests remain unchanged.",
        "v25_artifacts": {
            str(f.relative_to(OLD)): sha256_file(f)
            for f in old_files
            if f.name != "release.json"
        },
        "artifacts": {
            str(f.relative_to(P)): sha256_file(f)
            for f in files
            if f.name != "release.json"
        },
        "holdout": {
            "state": "SEALED",
            "new_2025_or_2026_fitting_selection_or_performance": False,
            "pristine_historical_lockbox_claim": False,
        },
        "limitations": [
            "Spread floors are uncalibrated scenarios, not observed historical order books",
            "No multi-child fills occurred in these replays; minimum-fee boundaries are covered by constructed tests",
            "New execution settings have not repeated the full v24 module factorial",
            "Corporate-action accounting still uses a ratio proxy",
        ],
        "publisher_sha256": sha256_file(Path(__file__)),
    }
    (P / "release.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        {
            k: receipt[k]
            for k in [
                "cases",
                "fills_checked",
                "lifecycle_events_checked",
                "tests_passed",
                "recommended_default",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
