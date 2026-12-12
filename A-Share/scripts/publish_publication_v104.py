"""Publish only the reviewed V104 report correction and its rendering evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256

from correct_publication_v104 import B104, correct_report, prepare


PARENT = ROOT / "data/processed/a_share_strategy_development_v101/delivery_release.json"
B104 = ROOT / "data/processed/a_share_publication_v104"


def main() -> None:
    require(PARENT.is_file(), "V101 parent delivery release is missing")
    tests_log = B104 / "tests.log"
    require(tests_log.is_file(), "V104 tests.log is missing")
    tests_text = tests_log.read_text()
    import re
    test_match = re.search(r"(\d+) passed", tests_text)
    require(test_match is not None and "FAILED" not in tests_text, "V104 tests.log does not show a clean pass")
    passed_tests = int(test_match.group(1))
    require(passed_tests > 1117, "V104 test count did not include the additional publication tests")
    volatility_path = B104 / "volatility_input_acceptance.json"
    require(volatility_path.is_file(), "V104 volatility-input audit is missing")
    volatility = json.loads(volatility_path.read_text())
    require(volatility.get("status") == "PASS", "V104 volatility-input audit must PASS before correction")
    require(volatility.get("backtest_rerun") is False, "Volatility-input audit must not rerun a backtest")
    require(volatility.get("sample_check_not_universe_wide") is True, "Volatility check scope disclosure missing")
    require(float(volatility.get("maximum_error_60", float("inf"))) <= 1e-12,
            "Lagged-60 volatility input check exceeds tolerance")
    require(float(volatility.get("maximum_difference_20", 0.0)) > 1e-6,
            "Volatility check does not distinguish the 20-day input")
    for relative, expected_hash in volatility.get("files", {}).items():
        source = ROOT / relative
        require(source.is_file() and sha256(source) == expected_hash,
                f"Volatility input source changed: {relative}")
    correction = prepare(passed_tests)

    parent = json.loads(PARENT.read_text())
    parent_files = parent["files"]
    parent_publication = parent["publication"]
    original_path = ROOT / parent_publication["PROJECT.md"]
    archived_readme = ROOT / parent_publication["README.md"]
    archived_config = ROOT / parent_publication["config/current_research.yaml"]
    for name, path in (("PROJECT.md", original_path), ("README.md", archived_readme),
                       ("config/current_research.yaml", archived_config)):
        require(path.is_file() and sha256(path) == parent_files[name], f"Sealed V101 source mismatch: {name}")

    old_report = original_path.read_text()
    new_report_path = ROOT / "PROJECT.md"
    new_report = new_report_path.read_text()
    require(new_report == correct_report(old_report, passed_tests),
            "Report differs beyond the sigma explanation and test-count correction")

    old_config = yaml.safe_load(archived_config.read_text())
    new_config = yaml.safe_load((ROOT / "config/current_research.yaml").read_text())
    require(new_config.get("status") == parent["economic_status"], "Economic status changed")
    require(new_config.get("selected_strategy") == old_config.get("selected_strategy"), "Selected strategy changed")
    require((ROOT / "README.md").read_bytes() == archived_readme.read_bytes(), "README is not byte-identical to parent")
    require(new_config.get("version") == "publication_correction_v104", "V104 config is not active")
    require(new_config.get("active_research_entry") == "scripts/verify_publication_v104.py", "Verifier not activated")
    require(new_config.get("report_renderer") == "scripts/render_publication_v104.js", "Renderer path mismatch")
    require(new_config.get("report_publisher") == "scripts/publish_publication_v104.py", "Publisher path mismatch")

    B104.mkdir(parents=True, exist_ok=True)
    node_modules = os.environ.get("QUANT_REPORT_NODE_MODULES", "/tmp/quant-report-math/node_modules")
    subprocess.run(["node", "scripts/render_publication_v104.js", node_modules], cwd=ROOT, check=True)
    rendered = json.loads((B104 / "render_validation.json").read_text())
    require(rendered.get("katex_errors") == 0 and rendered.get("all_figures_embedded") is True,
            "V104 report rendering failed")
    require(rendered.get("source_sha256") == sha256(new_report_path), "Renderer used a different report revision")
    require(rendered.get("html_sha256") == sha256(ROOT / "docs/PROJECT.html"), "Rendered HTML hash mismatch")

    source_paths = {
        "corrector": ROOT / "scripts/correct_publication_v104.py",
        "publisher": ROOT / "scripts/publish_publication_v104.py",
        "renderer": ROOT / "scripts/render_publication_v104.js",
        "verifier": ROOT / "scripts/verify_publication_v104.py",
        "label_and_sigma_source": ROOT / "scripts/prepare_final_evaluation_v88.py",
        "dated_cost_replay_source": ROOT / "scripts/replay_dated_costs_v100.py",
        "dated_cost_optimizer_source": ROOT / "src/quant_research/dated_cost_weights_v100.py",
        "volatility_input_acceptance": volatility_path,
        "volatility_input_check": B104 / "volatility_input_check.csv",
        "tests_log": tests_log,
    }
    source_hashes = {key: sha256(path) for key, path in source_paths.items()}
    economic_fields = (
        "economic_status", "development_goal_reached", "strategy_promoted",
        "production_approved", "pristine_independent_validation",
    )
    outcomes = {key: parent.get(key) for key in economic_fields}
    recipe_bytes = json.dumps(old_config.get("selected_strategy"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    recipe_hash = hashlib.sha256(recipe_bytes).hexdigest()
    acceptance = {
        "status": "PASS",
        "parent_delivery_sha256": sha256(PARENT),
        "parent_sha256": sha256(PARENT),
        "original_report_sha256": parent_files["PROJECT.md"],
        "new_report_sha256": sha256(new_report_path),
        "report_sha256": sha256(new_report_path),
        "source_code_sha256": source_hashes,
        "numeric_outcomes_unchanged": True,
        "metrics_unchanged": True,
        "numeric_outcome_check": "After restoring the single formula token and 1117-test count, the V104 report reproduces the sealed V101 report byte-for-byte.",
        "economic_outcomes_unchanged": True,
        "economic_outcomes": outcomes,
        "selected_strategy_unchanged": True,
        "selected_strategy_sha256": recipe_hash,
        "readme_unchanged": True,
        "changes": ["execution sigma symbol/window explanation", f"published test count {1117} to {passed_tests}",
                    "active publication entry metadata"],
        "passed_tests": passed_tests,
        "volatility_input_acceptance_sha256": sha256(volatility_path),
        "corrector_result": correction,
        "render_validation": rendered,
    }
    acceptance_path = B104 / "publication_acceptance.json"
    acceptance_path.write_text(json.dumps(acceptance, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "report_sha256": acceptance["new_report_sha256"],
                      "acceptance": str(acceptance_path)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
