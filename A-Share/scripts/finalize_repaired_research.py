"""Publish the repaired active research lineage while leaving held-out periods sealed."""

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
import joblib
import numpy as np
import pyarrow.parquet as pq
import yaml
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_manifest,
)
from build_repaired_research import DEST, INPUTS, LABELS, load, save

P = ROOT / "data/processed/a_share_framework_transfer_repaired_v24"
CFG = ROOT / "config/close5d_framework_transfer_repaired_v24.yaml"


def model_audit(cfg):
    scores = ROOT / cfg["scores"]
    sm = load(scores / "manifest.json")
    prepared = load(INPUTS / "manifest.json")
    assert (
        sha256_file(ROOT / "scripts/fit_framework_transfer.py") == sm["runner_sha256"]
    )
    assert sm["training_fingerprint"]["config_sha256"] == sha256_file(CFG)
    assert sm["training_fingerprint"]["prepared_sha256"] == sha256_file(
        INPUTS / "manifest.json"
    )
    assert sm["training_fingerprint"]["labels_sha256"] == sha256_file(
        LABELS / "manifest.json"
    )
    p = prepared["partitions"]["2020"]["files"]["rankx"]
    path = INPUTS / p["path"]
    assert sha256_file(path) == p["sha256"]
    sample = pq.read_table(
        path, filters=[("trade_date", "=", np.datetime64("2020-01-02").astype(object))]
    )
    x = sample.select(prepared["factor_columns"]).to_pandas().to_numpy()
    records = {}
    for name in ["ols", "ridge", "lasso", "elasticnet", "rf", "extratrees", "xgboost"]:
        rec = sm["fit_audits"][name]
        model_path = scores / rec["model_path"]
        assert sha256_file(model_path) == rec["model_sha256"]
        model = joblib.load(model_path)
        with threadpool_limits(limits=16):
            actual = model.predict(x)
        native = np.load(scores / "fit_cache" / f"{name}.npz")[name][: len(x)]
        np.testing.assert_allclose(actual, native, atol=1e-12, rtol=1e-10)
        records[name] = {
            "sample_rows": len(x),
            "max_abs_error": float(np.max(abs(actual - native))),
            "model_sha256": rec["model_sha256"],
        }
    result = {
        "research_sample": "2020-01-02",
        "models": records,
        "holdout_used": False,
        "score_manifest_sha256": sha256_file(scores / "manifest.json"),
    }
    save(P / "model_load_audit.json", result)


def run():
    cfg = yaml.safe_load(CFG.read_text())
    require_sealed_research_policy(cfg)
    for root in [DEST, INPUTS, LABELS]:
        assert_research_manifest(load(root / "manifest.json"))
    audit = load(P / "audit.json")
    clock = load(P / "clock_audit.json")
    evidence = load(P / "evidence.json")
    data_audit = load(DEST / "audit.json")
    protocol = load(P / "protocol.json")
    assert audit["runs"] == clock["cases"] == evidence["completed_cases"] == 216
    assert (
        data_audit["next_history_multiplier"] == 1
        and data_audit["verified_material_label_changes"] == 43
    )
    assert data_audit["daily_manifest_sha256"] == sha256_file(DEST / "manifest.json")
    assert data_audit["prepared_manifest_sha256"] == sha256_file(
        INPUTS / "manifest.json"
    )
    assert data_audit["labels_manifest_sha256"] == sha256_file(LABELS / "manifest.json")
    assert protocol["config_sha256"] == sha256_file(CFG)
    for phase in ["factorial", "controllers", "stress"]:
        digest = sha256_file(P / phase / "manifest.json")
        assert digest == evidence["manifests"][phase] == clock["phase_manifests"][phase]
        assert digest == audit["phase_manifests"][str((P / phase).relative_to(ROOT))]
    for name, digest in evidence["files"].items():
        assert sha256_file(P / name) == digest
    model_audit(cfg)
    current_path = ROOT / "config/current_research.yaml"
    current = yaml.safe_load(current_path.read_text())
    current["status"] = "active_repaired_chain_audited"
    current_path.write_text(yaml.safe_dump(current, sort_keys=False))
    (P / "tests.txt").write_bytes(Path("/tmp/repaired_v24_full_tests.log").read_bytes())
    tests = re.search(r"(\d+) passed", (P / "tests.txt").read_text().splitlines()[-1])
    assert tests
    report = (ROOT / "PROJECT.md").read_text()
    assert (
        "尚未接入主训练链" not in report
        and "**尚未完成的正式数据升级。**" not in report
    )
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", report):
        if not target.startswith(("http:", "https:", "#")) and not target.endswith(
            "/release.json"
        ):
            assert (ROOT / target.split("#")[0]).exists(), target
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
                "scipy",
                "matplotlib",
                "PyYAML",
                "pytest",
            ]
        },
    }
    save(P / "environment.json", env)
    code = sorted(
        set(
            [
                *ROOT.glob("src/quant_research/**/*.py"),
                *ROOT.glob("scripts/*.py"),
                *ROOT.glob("tests/*.py"),
                CFG,
                ROOT / "config/current_research.yaml",
                ROOT / "config/research_access_policy.yaml",
                ROOT / "config/close1d_repaired_v24.yaml",
                ROOT / "requirements-dev.lock",
                ROOT / "pyproject.toml",
            ]
        )
    )
    with tarfile.open(P / "source_snapshot.tar.gz", "w:gz") as archive:
        for path in code:
            archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
    save(
        P / "source_snapshot.json",
        {str(path.relative_to(ROOT)): sha256_file(path) for path in code},
    )
    parent = ROOT / "data/processed/a_share_framework_transfer_v23/release.json"
    old = load(parent)
    assert (
        hashlib.sha256(
            gzip.decompress((P / "previous_report.md.gz").read_bytes())
        ).hexdigest()
        == old["report"]["sha256"]
    )
    score_root = ROOT / cfg["scores"]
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
    receipt = {
        "protocol": cfg["protocol"],
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Known daily-price repair integrated into the full active training chain, with identical settings and paired historical research replays; no held-out evaluation.",
        "cases": 216,
        "sessions_per_case": 1212,
        "fills_checked": audit["fills_checked"],
        "orders_clock_checked": clock["orders"],
        "tests_passed": int(tests.group(1)),
        "report": {"path": "PROJECT.md", "sha256": sha256_file(ROOT / "PROJECT.md")},
        "current_pointer_sha256": sha256_file(current_path),
        "access_policy_sha256": sha256_file(
            ROOT / "config/research_access_policy.yaml"
        ),
        "config_sha256": sha256_file(CFG),
        "parent_release_sha256": sha256_file(parent),
        "corrected_daily_manifest_sha256": sha256_file(DEST / "manifest.json"),
        "corrected_inputs_manifest_sha256": sha256_file(INPUTS / "manifest.json"),
        "corrected_minute_manifest_sha256": sha256_file(
            DEST / "five_minute/manifest.json"
        ),
        "corrected_label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "refitted_stock_manifest_sha256": sha256_file(score_root / "manifest.json"),
        "refitted_market_manifest_sha256": sha256_file(
            ROOT / cfg["market_scores"] / "manifest.json"
        ),
        "repair_integrated_into_primary_training_chain": True,
        "holdout": {
            "state": "SEALED",
            "start_inclusive": "2025-01-01",
            "new_fitting": False,
            "new_model_selection": False,
            "new_performance_evaluation": False,
            "pristine_independent_claim": False,
            "legacy_disclosure": "Prior project repeatedly inspected historical OOS through 2026-09-30; current isolation does not erase that history.",
            "unseal": "Only after final protocol confirmation and explicit user instruction.",
        },
        "historical_1534_candidate_not_republished_as_corrected": True,
        "source_files": len(code),
        "source_snapshot_sha256": sha256_file(P / "source_snapshot.tar.gz"),
        "artifacts": {
            str(path.relative_to(P)): sha256_file(path)
            for path in files
            if path.name != "release.json"
        },
        "publisher_sha256": sha256_file(Path(__file__)),
    }
    save(P / "release.json", receipt)
    print(
        {
            k: receipt[k]
            for k in [
                "cases",
                "fills_checked",
                "orders_clock_checked",
                "tests_passed",
                "repair_integrated_into_primary_training_chain",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
