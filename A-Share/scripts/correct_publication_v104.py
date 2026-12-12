"""Prepare the narrow V104 publication correction from sealed V101 sources."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256


PARENT = ROOT / "data/processed/a_share_strategy_development_v101/delivery_release.json"
B104 = ROOT / "data/processed/a_share_publication_v104"
PUBLICATION_FILES = ("PROJECT.md", "README.md", "config/current_research.yaml")
OLD_SIGMA = r"\sigma_{20,i}"
NEW_SIGMA = r"\sigma_i^{\mathrm{exec}}"
EXPLANATION = (
    r"说明：$\sigma_i^{\mathrm{exec}}$ 表示执行器当时已知的波动率；开发期取前一交易日已知的 60 日滚动波动率，"
    r"按证券前向填充后滞后一行，仍缺值时以 2% 起步。优化器仅在该值非法时，才回退到当时已知的 20 日波动率。"
)
CONFIG_FIELDS = {
    "version", "active_research_entry", "active_execution_entry", "active_evaluation_entry",
    "active_research_protocol", "active_evaluation_protocol", "delivery_release", "report_evidence",
    "report_publisher", "report_renderer", "report_reading_copy",
}


def parent_sources() -> tuple[dict[str, Any], dict[str, Path]]:
    require(PARENT.is_file(), f"Missing parent V101 delivery release: {PARENT}")
    release = json.loads(PARENT.read_text())
    require(isinstance(release.get("files"), dict), "Parent release has no file manifest")
    require(isinstance(release.get("publication"), dict), "Parent release has no publication archive map")
    sources: dict[str, Path] = {}
    for name in PUBLICATION_FILES:
        require(name in release["files"] and name in release["publication"], f"Parent release is missing {name}")
        expected = release["files"][name]
        archived = ROOT / release["publication"][name]
        require(archived.is_file() and sha256(archived) == expected,
                f"V101 archived publication hash mismatch: {name}")
        sources[name] = archived
    return release, sources


def correct_report(old_report: str, passed_tests: int) -> str:
    require(old_report.count(OLD_SIGMA) == 1, "Expected exactly one sigma_20,i formula in the V101 report")
    count_pattern = re.compile(r"代码通过(\d+)项测试")
    require(count_pattern.findall(old_report) == ["1117"],
            "Expected the sealed V101 report to state 1117 passed tests exactly once")
    token_at = old_report.index(OLD_SIGMA)
    block_start = old_report.rfind("$$\n", 0, token_at)
    block_end = old_report.find("\n$$", token_at)
    require(block_start >= 0 and block_end >= 0, "Target execution-cost formula is not in a display-math block")
    block_end += len("\n$$")
    old_block = old_report[block_start:block_end]
    require(OLD_SIGMA in old_block and old_block.count(OLD_SIGMA) == 1, "Unexpected target formula block")
    new_block = old_block.replace(OLD_SIGMA, NEW_SIGMA)
    new_report = old_report[:block_start] + new_block + "\n\n" + EXPLANATION + old_report[block_end:]
    new_report = count_pattern.sub(f"代码通过{passed_tests}项测试", new_report, count=1)
    # Reversing only the formula token and inserted explanation must recover every
    # original character, including all metrics, tables, and figure references.
    normalized = new_report.replace("\n\n" + EXPLANATION, "", 1).replace(NEW_SIGMA, OLD_SIGMA, 1)
    normalized = normalized.replace(f"代码通过{passed_tests}项测试", "代码通过1117项测试", 1)
    require(normalized == old_report, "Correction changed text outside the formula and its explanation")
    require(new_report.count("![") == old_report.count("!["), "Figure references changed")
    return new_report


def updated_config(old_yaml: str) -> str:
    original = yaml.safe_load(old_yaml)
    require(isinstance(original, dict), "Parent current_research.yaml is not a mapping")
    updated = dict(original)
    updated.update(
        version="publication_correction_v104",
        active_research_entry="scripts/verify_publication_v104.py",
        active_execution_entry=None,
        active_evaluation_entry="scripts/verify_publication_v104.py",
        active_research_protocol=original.get("active_research_protocol"),
        active_evaluation_protocol=original.get("active_evaluation_protocol"),
        delivery_release="data/processed/a_share_publication_v104/delivery_release.json",
        report_evidence="data/processed/a_share_publication_v104",
        report_publisher="scripts/publish_publication_v104.py",
        report_renderer="scripts/render_publication_v104.js",
        report_reading_copy="docs/PROJECT.html",
    )
    require(updated.get("status") == original.get("status"), "Economic status changed in active config")
    require(updated.get("selected_strategy") == original.get("selected_strategy"), "Selected strategy changed in active config")
    for key, value in original.items():
        if key not in CONFIG_FIELDS:
            require(updated.get(key) == value, f"Unexpected active config change: {key}")
    return yaml.safe_dump(updated, sort_keys=False, allow_unicode=True)


def prepare(passed_tests: int) -> dict[str, Any]:
    require(isinstance(passed_tests, int) and passed_tests > 1117, "V104 test count must exceed the sealed V101 count")
    volatility = B104 / "volatility_input_acceptance.json"
    require(volatility.is_file() and json.loads(volatility.read_text()).get("status") == "PASS",
            "Volatility input audit must PASS before correcting publication")
    release, sources = parent_sources()
    original_report = sources["PROJECT.md"].read_text()
    original_readme = sources["README.md"].read_bytes()
    original_config = sources["config/current_research.yaml"].read_text()
    corrected = correct_report(original_report, passed_tests)
    config_text = updated_config(original_config)

    report_path = ROOT / "PROJECT.md"
    config_path = ROOT / "config/current_research.yaml"
    current_report = report_path.read_text()
    require(current_report in (original_report, corrected), "Live PROJECT.md differs from both V101 and corrected V104")
    if current_report != corrected:
        report_path.write_text(corrected)
    # README is intentionally byte-identical to the V101 publication archive.
    require((ROOT / "README.md").read_bytes() == original_readme, "README changed unexpectedly")
    current_config = config_path.read_text()
    require(current_config in (original_config, config_text), "Live current_research.yaml differs from V101/V104")
    if current_config != config_text:
        config_path.write_text(config_text)
    return {
        "parent_sha256": sha256(PARENT),
        "original_report_sha256": sha256(sources["PROJECT.md"]),
        "new_report_sha256": sha256(report_path),
        "readme_sha256": sha256(ROOT / "README.md"),
        "original_config_sha256": sha256(sources["config/current_research.yaml"]),
        "new_config_sha256": sha256(config_path),
        "economic_status": release["economic_status"],
        "passed_tests": passed_tests,
        "numeric_outcomes_unchanged": True,
        "selected_strategy_unchanged": True,
        "readme_unchanged": True,
    }


def main() -> None:
    log = B104 / "tests.log"
    require(log.is_file(), "Run the V104 test suite first; tests.log is missing")
    log_text = log.read_text()
    result = re.search(r"(\d+) passed", log_text)
    require(result is not None and "FAILED" not in log_text, "V104 tests.log has no clean passed count")
    print(json.dumps(prepare(int(result.group(1))), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
