"""Freeze factor definitions, diagnostics and raw partitions without promoting models."""

from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import tarfile
import sys
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file

P = ROOT / "data/processed/a_share_factor_library_v29"


def verify():
    r = json.loads((P / "release.json").read_text())
    for path, digest in r["artifacts"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert (
        hashlib.sha256(gzip.decompress((P / "report.md.gz").read_bytes())).hexdigest()
        == r["report_sha256"]
    )
    return r


def run():
    if (P / "release.json").exists():
        verify()
        print("Published factor library verified; no overwrite.")
        return
    manifest = json.loads((P / "manifest.json").read_text())
    assert (
        sha256_file(P / "executed_builder.py")
        == manifest["fingerprint"]["builder_sha256"]
    )
    assert (
        sha256_file(ROOT / "src/quant_research/rich_factor_library.py")
        == manifest["fingerprint"]["calculator_sha256"]
    )
    audit = json.loads((P / "audit.json").read_text())
    assert (
        not manifest["holdout_accessed"]
        and not manifest["labels_read"]
        and manifest["factors"] == 261
    )
    assert audit["manifest_sha256"] == sha256_file(P / "manifest.json")
    parent = ROOT / "data/processed/a_share_platform_study_v28/release.json"
    prior = json.loads(parent.read_text())
    assert (
        hashlib.sha256(
            gzip.decompress((P / "previous_report.md.gz").read_bytes())
        ).hexdigest()
        == prior["report"]["sha256"]
    )
    tests = int(
        re.search(
            r"(\d+) passed", (P / "tests.txt").read_text().splitlines()[-1]
        ).group(1)
    )
    report = ROOT / "PROJECT.md"
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", report.read_text()):
        if not target.startswith(("https:", "http:", "#")):
            assert (ROOT / target.split("#")[0]).exists(), target
    current = ROOT / "config/current_research.yaml"
    pointer = yaml.safe_load(current.read_text())
    pointer["candidate_factor_library"] = "data/processed/a_share_factor_library_v29"
    pointer["candidate_factor_selection"] = (
        "data/processed/a_share_factor_library_v29/selections/train_pruned_rankx.yaml"
    )
    pointer["candidate_factor_policy"] = (
        "Raw candidates only; existing model/execution reference unchanged. Selection uses pre-2020 X, never test outcomes."
    )
    current.write_text(yaml.safe_dump(pointer, sort_keys=False))
    source = sorted(
        set(
            [
                *ROOT.glob("src/quant_research/**/*.py"),
                *ROOT.glob("scripts/*.py"),
                *ROOT.glob("tests/*.py"),
                *ROOT.glob("config/*.yaml"),
                ROOT / "README.md",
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
    (P / "environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "packages": {
                    n: importlib.metadata.version(n)
                    for n in [
                        "numpy",
                        "pandas",
                        "pyarrow",
                        "scipy",
                        "scikit-learn",
                        "PyYAML",
                        "matplotlib",
                        "baostock",
                    ]
                },
            },
            indent=2,
        )
        + "\n"
    )
    (P / "report.md.gz").write_bytes(gzip.compress(report.read_bytes(), mtime=0))
    artifacts = [
        *P.glob("*.json"),
        *P.glob("*.csv"),
        *P.glob("*.npz"),
        *P.glob("*.parquet"),
        *P.glob("selections/*.yaml"),
        *P.glob("figures/*.png"),
        P / "tests.txt",
        P / "source_snapshot.tar.gz",
        P / "report.md.gz",
        ROOT / "config/rich_factor_library_v29.yaml",
    ]
    artifacts.extend(P / part["path"] for part in manifest["partitions"].values())
    probe = json.loads((P / "source_probe.json").read_text())
    if probe.get("sample_path"):
        artifacts.append(ROOT / probe["sample_path"])
    artifacts.append(P / "executed_builder.py")
    result = {
        "protocol": "rich_factor_library_v29",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "factors": 261,
        "new": 168,
        "statement_definitions_not_materialized": 27,
        "holdout_accessed": False,
        "labels_read": False,
        "model_refit": False,
        "backtest_run": False,
        "tests_passed": tests,
        "parent_release_sha256": sha256_file(parent),
        "report_sha256": sha256_file(report),
        "artifacts": {
            str(f.relative_to(ROOT)): sha256_file(f) for f in sorted(set(artifacts))
        },
        "current_pointer_sha256": sha256_file(current),
    }
    (P / "release.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "artifacts"})


if __name__ == "__main__":
    run()
