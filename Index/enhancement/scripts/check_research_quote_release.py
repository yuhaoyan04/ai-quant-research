"""Publish or verify the scoped retrospective quotation research release."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from index_paths import ENHANCEMENT, INDEX

QA_BUNDLE = INDEX / "enhancement/analysis/full-history-data-20261209-v17"
QA_MANIFEST_SHA256 = "52ff11b362009e03d5dcdb5d78af601fb126e78dc068ef97e7ac5a3a51b45ed1"
DEFAULT_BUNDLE = INDEX / "enhancement/analysis/research-quote-release-20261209-v1"
STAGE = ENHANCEMENT / "config/research-stage.json"
SCOPE = "retrospective_price_and_reference_proxy"
RELEASE_ID = "research-quote-release-20261209-v1"
HISTORICAL_YEARS = tuple(range(2006, 2025))
ISOLATED_YEARS = (2025, 2026)
CONFLICT_LEDGER = "historical_reference_certificates/unresolved_prior_bars.csv"
PUBLIC_FILES = {"panel_manifest.json", "independent_audit.json", "summary.json", "pending.json"}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def zero(value):
    return type(value) is int and value == 0


def frozen_qa():
    manifest_path = QA_BUNDLE / "manifest.json"
    require(digest(manifest_path) == QA_MANIFEST_SHA256, "Frozen v17 manifest changed")
    files = read_json(manifest_path)["files"]
    names = (
        "summary.json", "decision.json", "acceptance_inputs.json", "candidate_raw_manifest.json",
        "reserve/summary.json", "prior_bar_review/summary.json", CONFLICT_LEDGER,
    )
    for name in names:
        require(digest(QA_BUNDLE / name) == files[name], f"Frozen v17 receipt changed: {name}")
    summary = read_json(QA_BUNDLE / "summary.json")
    decision = read_json(QA_BUNDLE / "decision.json")
    inputs = read_json(QA_BUNDLE / "acceptance_inputs.json")
    reserve = read_json(QA_BUNDLE / "reserve/summary.json")
    raw = read_json(QA_BUNDLE / "candidate_raw_manifest.json")
    conflict = read_json(QA_BUNDLE / "prior_bar_review/summary.json")
    historical_checks = (
        "historical_arithmetic", "all_required_connections_proved", "all_internal_sessions_explained",
        "all_local_source_securities_present", "historical_risk_warning_status",
        "independent_stock_status_census",
    )
    require(all(decision["checks"][key] is True for key in historical_checks),
            "Required historical quotation evidence is incomplete")
    require(decision["test_data_remain_sealed"] is True
            and decision["final_strategy_test_access_authorized"] is False
            and decision["formal_trading_admission"] is False
            and decision["complete_global_history_sealed"] is False,
            "Original historical and strategy gates changed")
    require(inputs["reserved"]["operational_quality_checks_passed"] is True
            and inputs["reserved"]["observed_reference_quote_checks_passed"] is True
            and inputs["reserved"]["company_action_chain_certified"] is False
            and reserve["strategy_test_state"] == "SEALED",
            "Isolated market QA scope changed")
    return summary, reserve, raw, conflict


def pending_items(qa, conflict):
    return [
        {
            "item": "conflicting_predecessor_quote",
            "count": qa["unresolved_prior_bar_source_conflicts"],
            "unit": "security_date",
            "security_id": conflict["security"],
            "date": conflict["trade_date"],
            "status": "DISPUTED_RAW_QUOTE_EXCLUDED_MARK_CARRIED",
            "evidence": f"../{QA_BUNDLE.name}/{CONFLICT_LEDGER}",
        },
        {
            "item": "historical_holder_stock_terms",
            "count": qa["historical_holder_stock_field_counts"]["CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS"],
            "unit": "event_case",
            "status": "UNRESOLVED_PHYSICAL_ENTITLEMENT",
            "evidence": f"../{QA_BUNDLE.name}/entitlements/open_stock_fields.csv",
        },
        {
            "item": "reserved_actual_holder_fields",
            "count": qa["reserved_actual_field_cases_after_primary_review"],
            "unit": "event_case",
            "status": "UNRESOLVED_PHYSICAL_ENTITLEMENT",
            "evidence": f"../{QA_BUNDLE.name}/distributions/actual_field_cases_requiring_review.csv",
        },
        {
            "item": "reserved_absent_action_record",
            "count": qa["reserved_no_action_record_not_zero_proof"],
            "unit": "connection_case",
            "status": "ZERO_PHYSICAL_ENTITLEMENT_UNPROVED",
            "evidence": f"../{QA_BUNDLE.name}/distributions/summary.json",
        },
        {
            "item": "full_physical_wealth_and_account_delivery",
            "status": "UNPROVED",
            "evidence": f"../{QA_BUNDLE.name}/decision.json",
        },
        {
            "item": "point_in_time_basket_availability_and_membership",
            "status": "UNPROVED_FOR_FORMAL_ADMISSION",
            "evidence": "../csi1000-admission-explained-v1/summary.json",
        },
        {
            "item": "reserved_strategy_test",
            "status": "SEALED",
            "evidence": "../../config/research-stage.json",
        },
    ]


def verify_stage(bundle=None):
    stage = read_json(STAGE)
    require(stage["full_history_evidence_sha256"] == QA_MANIFEST_SHA256
            and stage["complete_global_history_sealed"] is False
            and stage["full_history_candidate_promoted"] is False
            and stage["formal_trading_admission"] is False
            and stage["test_access_authorized"] is False
            and stage["test_data_remain_sealed"] is True
            and stage["passing_candidates"] == []
            and stage["final_test_gate"]["test_access_authorized"] is False
            and stage["final_test_gate"]["test_data_remain_sealed"] is True,
            "Active strategy, physical history or formal admission gate changed")
    active = stage.get("research_quote_release")
    if active is not None:
        active_bundle = (INDEX / active["bundle"]).resolve()
        require(active_bundle == DEFAULT_BUNDLE.resolve() and valid_sha256(active["manifest_sha256"]),
                "Active quotation release binding changed")
        if bundle is not None:
            require(active["manifest_sha256"] == digest(bundle / "manifest.json"),
                    "Active quotation release manifest changed")


def verify_hashes(hashes, expected):
    for path, sha in expected.items():
        require(hashes.get(path) == sha, f"Missing or changed audited source: {path}")
    for path, sha in hashes.items():
        relative = Path(path)
        require(relative.parts and relative.parts[0] == "Index"
                and ".." not in relative.parts and relative.as_posix() == path and valid_sha256(sha),
                f"Invalid source binding: {path}")


def expected_sources(raw, frozen_manifest):
    base = "Index/enhancement"
    candidate = f"{base}/data/full-history-candidate-20261209-v21"
    reserve = f"{base}/data/isolated-reserved-market-candidate-20261208-v4"
    release = f"{base}/analysis/{QA_BUNDLE.name}"
    return {
        f"{candidate}/history.parquet": raw["history_sha256"],
        f"{candidate}/manifest.json": frozen_manifest["source_manifests"]["candidate"],
        f"{reserve}/manifest.json": "29d4a405b169121dd988f7fcc7f63fb27b1bf3e1b95c7f3dcf70e01f64eaa60a",
        f"{reserve}/year=2025/data.parquet": "e77de1f30e5a62f20a8cbd0c81fc27ab816efdbc1a3ca688f7f87d19749d5ce0",
        f"{reserve}/year=2026/data.parquet": "8ff97f5c8a042c789b2857c24733f8e510cff2cc8f70646f44feb06a709b1e5d",
        f"{release}/manifest.json": QA_MANIFEST_SHA256,
        f"{release}/decision.json": frozen_manifest["files"]["decision.json"],
        f"{base}/data/pre2025-szse-000616-public-conflict-receipt-20261209-v1.json":
            "38121e734e98721e03876d040ca4e805c05ad931f3d82133a2a66f27adfdf414",
        f"{base}/analysis/000616-monthly-reconciliation-v1/manifest.json":
            "698dea969ec0fa44fe6d5dd6f7c74cbb73a4badd6fc61a5066f3bc6065121922",
        f"{base}/analysis/000616-monthly-reconciliation-v1/reconciliation.json":
            "8ffe3aa96c8db802ee4805e298fb3ddf4f52b7befb12975e875459305c1ca983",
    }


AUDIT_CHECKS = {
    "source_and_release_hashes", "exact_source_key_coverage", "chronology",
    "unmodified_market_fields", "disputed_000616_and_reopening_treatment",
    "forward_only_valuation_marks", "observed_execution_and_capacity", "market_only_schema",
}
MARKET_COLUMNS = {
    "security_id", "instrument_id", "trade_date", "available_date", "observed_trade",
    "trade_status", "is_st", "open", "high", "low", "close", "pre_close", "volume", "amount",
}
TREATMENT_COLUMNS = {"execution_eligible", "modeled_volume_capacity", "mark_close", "price_treatment"}
ACTIVITY_COUNTERS = {
    "reserved_factor_or_label_values_decoded", "reserved_stock_or_portfolio_returns_computed",
    "strategy_outcomes_evaluated", "new_fits", "new_backtests",
}


def verify_partition_counts(panel, audit, qa, reserve):
    rows = panel["years"]
    audited = audit["yearly"]
    years = HISTORICAL_YEARS + ISOLATED_YEARS
    require(tuple(row["year"] for row in rows) == years
            and tuple(row["year"] for row in audited) == years,
            "Missing, reordered or repeated market partitions")
    for row, proof in zip(rows, audited, strict=True):
        year = row["year"]
        require(valid_sha256(row["sha256"]) and row["sha256"] == proof["sha256"]
                and type(row["rows"]) is int and row["rows"] > 0
                and row["rows"] == proof["rows"]
                and row["sessions"] == proof["sessions"]
                and row["first_date"] == proof["first_session"]
                and row["last_date"] == proof["last_session"]
                and row["eligible_rows"] == proof["execution_eligible_rows"]
                and row["rows"] - row["missing_mark_rows"] == proof["valuation_mark_rows"]
                and row["disputed_rows"] + row["disputed_carry_rows"] == proof["disputed_or_related_halt_rows"],
                f"Independent market receipt disagrees with partition {year}")
    require(sum(row["rows"] for row in rows if row["year"] in HISTORICAL_YEARS) == qa["history_rows"],
            "Historical quote coverage differs from frozen v17 QA")
    require({row["year"]: row["rows"] for row in rows if row["year"] in ISOLATED_YEARS}
            == {row["year"]: row["candidate_rows"] for row in reserve["years"]},
            "Isolated reserve quote coverage differs from frozen v17 QA")

    totals = panel["totals"]
    required = {
        "rows", "observed_trade_rows", "eligible_rows", "disputed_rows", "disputed_carry_rows",
        "invalid_trade_ohlc", "invalid_trade_size", "invalid_trade_reference",
        "first_row_invalid_trade_reference", "active_without_observed_trade", "missing_mark_rows",
        "missing_st_rows",
    }
    require(required <= totals.keys(), "Incomplete annual data quality counts")
    for field, count in totals.items():
        require(type(count) is int and count >= 0
                and all(type(row[field]) is int and row[field] >= 0 and row[field] == proof[field]
                        for row, proof in zip(rows, audited, strict=True))
                and count == sum(row[field] for row in rows),
                f"Panel inventory does not reconcile: {field}")
    require(totals["disputed_rows"] == qa["unresolved_prior_bar_source_conflicts"] == 1
            and totals["disputed_carry_rows"] == 2
            and totals["invalid_trade_reference"] == totals["first_row_invalid_trade_reference"]
            and all(zero(totals[key]) for key in ("invalid_trade_ohlc", "invalid_trade_size", "missing_st_rows")),
            "Unexpected disputed quote, repeated missing reference, invalid trade or missing status")
    return totals


def evaluate(panel_manifest_path, audit_path, qa, reserve, raw, conflict):
    panel = read_json(panel_manifest_path)
    audit = read_json(audit_path)
    panel_sha = digest(panel_manifest_path)
    require(panel["protocol"] == "retrospective_quote_panel_v1"
            and panel["computed_returns"] is False
            and panel["reserved_strategy_test_open"] is False,
            "Market panel exceeded its authorized scope")
    require(set(panel["input_columns"]) == MARKET_COLUMNS
            and set(panel["output_columns"]) == MARKET_COLUMNS | TREATMENT_COLUMNS,
            "Panel contains fields outside the market-only scope")
    require(audit["protocol"] == "independent_retrospective_price_panel_audit_v1"
            and audit["overall_passed"] is True
            and audit["panel_manifest_sha256"] == panel_sha
            and audit["strategy_test_state"] == "SEALED"
            and all(zero(audit[key]) for key in ACTIVITY_COUNTERS),
            "Independent audit failed, refers to a different panel or exceeds its authorization")
    require(AUDIT_CHECKS <= audit["checks"].keys()
            and all(value is True for value in audit["checks"].values()),
            "Independent audit is incomplete")
    require(panel["builder_sha256"] == digest(ENHANCEMENT / "scripts/build_retrospective_price_panel.py")
            and audit["source_code_sha256"] == digest(ENHANCEMENT / "scripts/audit_retrospective_price_panel.py")
            and audit["source_code_sha256"] != panel["builder_sha256"],
            "Builder or independent verifier source changed")
    expected = expected_sources(raw, read_json(QA_BUNDLE / "manifest.json"))
    verify_hashes(audit["verified_input_sha256"], expected)
    panel_sources = {f"Index/enhancement/data/{path}": sha for path, sha in panel["sources"].items()}
    require(all(audit["verified_input_sha256"].get(path) == sha for path, sha in panel_sources.items()),
            "Auditor did not independently verify every panel input")
    for path, sha in expected.items():
        if "/data/" in path and (path.endswith(".parquet") or "reserved" in path):
            require(panel_sources.get(path) == sha, f"Panel misses required market source: {path}")

    totals = verify_partition_counts(panel, audit, qa, reserve)
    active_anomaly = totals["active_without_observed_trade"]
    pending = pending_items(qa, conflict) + [
        {
            "item": "first_observed_trade_without_reference",
            "count": totals["first_row_invalid_trade_reference"],
            "unit": "security_date",
            "status": "NO_PROXY_LINK_INFERRED",
            "evidence": "panel_manifest.json",
        },
        {
            "item": "active_status_without_observed_trade",
            "count": active_anomaly,
            "unit": "security_date",
            "status": "NO_MODELED_EXECUTION",
            "evidence": "panel_manifest.json",
        },
        {
            "item": "missing_valuation_mark",
            "count": totals["missing_mark_rows"],
            "unit": "security_date",
            "status": "NO_MARK_INFERRED",
            "evidence": "panel_manifest.json",
        },
    ]
    summary = {
        "release_id": RELEASE_ID,
        "scope": SCOPE,
        "research_quote_release_passed": True,
        "panel_manifest_sha256": panel_sha,
        "independent_audit_sha256": digest(audit_path),
        "frozen_qa_manifest_sha256": QA_MANIFEST_SHA256,
        "development_ceiling": "2024-12-31",
        "historical_market_years": list(HISTORICAL_YEARS),
        "isolated_market_qa_years": list(ISOLATED_YEARS),
        "first_session": panel["years"][0]["first_date"],
        "last_session": panel["years"][-1]["last_date"],
        "historical_rows": qa["history_rows"],
        "isolated_market_qa_rows": sum(row["candidate_rows"] for row in reserve["years"]),
        "total_rows": totals["rows"],
        "panel_counts": totals,
        "quoted_reference_proxy_policy": {
            "basis": "observed_raw_quote_and_verified_reference_price",
            "future_research_denominator": "pre_close",
            "nontrade_valuation": "causal_mark_close",
            "disputed_predecessor": "no_observation_no_execution_carry_last_verified_mark",
            "physical_entitlements": "outside_release_scope",
        },
        "strategy_inputs_promoted": False,
        "physical_entitlements_certified": False,
        "complete_global_history_sealed": False,
        "formal_trading_admission": False,
        "test_data_remain_sealed": True,
        "test_access_authorized": False,
        **{key: 0 for key in sorted(ACTIVITY_COUNTERS)},
    }
    return summary, pending


def verify_bundle_files(bundle):
    manifest = read_json(bundle / "manifest.json")
    require(manifest["release_id"] == RELEASE_ID and manifest["schema_version"] == 1
            and manifest["frozen_qa_manifest_sha256"] == QA_MANIFEST_SHA256,
            "Unexpected public release manifest")
    require(set(manifest["files"]) == PUBLIC_FILES
            and {p.name for p in bundle.iterdir()} == PUBLIC_FILES | {"manifest.json"},
            "Public receipt files differ from the release contract")
    for name, sha in manifest["files"].items():
        require(digest(bundle / name) == sha, f"Public quotation receipt has changed: {name}")
    return manifest


def write_release(output, panel, audit):
    qa, reserve, raw, conflict = frozen_qa()
    require(not output.exists(), f"Release output already exists: {output}")
    verify_stage()
    panel_manifest = panel / "manifest.json"
    summary, pending = evaluate(panel_manifest, audit, qa, reserve, raw, conflict)
    panel_info = read_json(panel_manifest)
    require(digest(panel / "yearly.csv") == panel_info["yearly_sha256"], "Private yearly inventory changed")
    for row in panel_info["years"]:
        private = panel / f"year={row['year']}/data.parquet"
        require(digest(private) == row["sha256"], f"Private partition changed: {row['year']}")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        (bundle / "panel_manifest.json").write_bytes(panel_manifest.read_bytes())
        (bundle / "independent_audit.json").write_bytes(audit.read_bytes())
        write_json(bundle / "summary.json", summary)
        write_json(bundle / "pending.json", pending)
        write_json(bundle / "manifest.json", {
            "schema_version": 1,
            "release_id": RELEASE_ID,
            "frozen_qa_manifest_sha256": QA_MANIFEST_SHA256,
            "files": {name: digest(bundle / name) for name in sorted(PUBLIC_FILES)},
        })
        verify(bundle)
        output.mkdir()
        written = []
        try:
            for name in [*sorted(PUBLIC_FILES), "manifest.json"]:
                target = output / name
                with target.open("xb") as stream:
                    written.append(target)
                    stream.write((bundle / name).read_bytes())
            verify(output)
        except Exception:
            for target in reversed(written):
                target.unlink()
            output.rmdir()
            raise
    return summary


def verify(bundle=DEFAULT_BUNDLE):
    bundle = Path(bundle)
    verify_bundle_files(bundle)
    verify_stage(bundle)
    summary, pending = evaluate(
        bundle / "panel_manifest.json", bundle / "independent_audit.json", *frozen_qa(),
    )
    require(read_json(bundle / "summary.json") == summary, "Release decision differs from evidence")
    require(read_json(bundle / "pending.json") == pending, "Pending inventory differs from evidence")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--panel", type=Path, help="Private panel directory to publish")
    parser.add_argument("--audit", type=Path, help="Private independent audit JSON")
    parser.add_argument("--output", type=Path, help="New public bundle directory")
    parser.add_argument("--require-release", action="store_true")
    args = parser.parse_args()
    if any((args.panel, args.audit, args.output)):
        if not all((args.panel, args.audit, args.output)):
            parser.error("--panel, --audit and --output must be supplied together")
        summary = write_release(args.output, args.panel, args.audit)
    else:
        summary = verify(args.bundle)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.require_release and not summary["research_quote_release_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
