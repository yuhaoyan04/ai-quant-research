"""Freeze the candidate study without promoting a historical winner to production."""

from datetime import datetime, timezone
import gzip
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import tarfile
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import require_sealed_research_policy

P = ROOT / "data/processed/a_share_platform_study_v28"


def run():
    if (P / "release.json").exists():
        release = json.loads((P / "release.json").read_text())
        for rel, h in release["artifacts"].items():
            assert sha256_file(ROOT / rel) == h
        print("Published v28 artifacts verified; no overwrite.")
        return
    cfg = ROOT / "config/feature_platform_v28.yaml"
    require_sealed_research_policy(yaml.safe_load(cfg.read_text()))
    audit = json.loads((P / "audit.json").read_text())
    assert not audit["holdout_accessed"] and audit["cases"] == 66
    compat = json.loads((P / "compatibility/audit.json").read_text())
    assert compat["exact_legacy_ledgers"] == 5
    scores = json.loads((P / "scores/manifest.json").read_text())
    assert scores["fingerprint"]["config_sha256"] == sha256_file(cfg)
    assert scores["fingerprint"]["runner_sha256"] == sha256_file(
        ROOT / "scripts/fit_platform_study.py"
    )
    text = (P / "tests.txt").read_text()
    match = re.search(r"(\d+) passed", text.splitlines()[-1])
    assert match and "failed" not in text.splitlines()[-1]
    report = ROOT / "PROJECT.md"
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", report.read_text()):
        if not target.startswith(("http:", "https:", "#")):
            assert (ROOT / target.split("#")[0]).exists(), target
    current = ROOT / "config/current_research.yaml"
    pointer = yaml.safe_load(current.read_text())
    pointer["candidate_study_config"] = "config/feature_platform_v28.yaml"
    pointer["candidate_study_results"] = "data/processed/a_share_platform_study_v28"
    pointer["candidate_promotion"] = (
        "Not promoted; preserve the v27 reference until an explicit protocol decision."
    )
    current.write_text(yaml.safe_dump(pointer, sort_keys=False))
    env = {
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in [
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
                *ROOT.glob("config/*.yaml"),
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
    (P / "report.md.gz").write_bytes(gzip.compress(report.read_bytes(), mtime=0))
    artifacts = [
        P / "audit.json",
        P / "protocol.json",
        P / "design.json",
        P / "scores/manifest.json",
        P / "comparison.csv",
        P / "case_audits.csv",
        P / "factor_pool_pairs.csv",
        P / "factor_pool_effect.json",
        P / "daily_returns.parquet",
        P / "benchmark_excess.csv",
        P / "training_redundancy.csv",
        P / "base_training_ic.csv",
        P / "pool_training_ic.csv",
        P / "portfolio_design.json",
        P / "source_snapshot.tar.gz",
        P / "source_snapshot.json",
        P / "tests.txt",
        P / "environment.json",
        *P.glob("figures/*.png"),
        ROOT / "data/processed/a_share_feature_expansion_v28/manifest.json",
        ROOT / "data/processed/a_share_feature_expansion_v28/quality_audit.json",
        ROOT / "data/processed/a_share_feature_expansion_v28/later_formula_audit.json",
        ROOT / "data/processed/a_share_platform_labels_v28/manifest.json",
        ROOT / "data/processed/a_share_platform_labels_v28/audit.json",
    ]
    artifacts.extend(P.glob("backtest_full_v2/batch_*/runs/manifest.json"))
    artifacts.extend(P.glob("backtest_full_v2/batch_*/market/manifest.json"))
    artifacts.extend(P.glob("backtest_full_v2/batch_*/scores/manifest.json"))
    artifacts.extend(P.glob("fit_cache/*.json"))
    artifacts.extend(P.glob("models/*.joblib"))
    parent = ROOT / "data/processed/a_share_complete_decisions_v27/release.json"
    receipt = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "platform_study_v28",
        "candidate_only": True,
        "holdout_accessed": False,
        "tests_passed": int(match.group(1)),
        "cases": 66,
        "parent_release_sha256": sha256_file(parent),
        "report": {
            "path": "PROJECT.md",
            "sha256": sha256_file(report),
            "frozen_copy": "report.md.gz",
        },
        "artifacts": {str(f.relative_to(ROOT)): sha256_file(f) for f in artifacts},
        "current_pointer_sha256": sha256_file(current),
        "limitation": "Reused historical research; new factors are price/amount transformations, financial-vintage and execution-queue limits remain.",
    }
    (P / "release.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "artifacts"}, indent=2))


if __name__ == "__main__":
    run()
