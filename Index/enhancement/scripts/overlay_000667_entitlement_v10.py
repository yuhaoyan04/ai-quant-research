"""Build schema-compatible v10 holder evidence and append the 000667 terms."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overlay_000667_entitlement_v9 import DEFAULT_DECISIONS, DEFAULT_PROOF, DEFAULT_SOURCE, build_overlay, verify_source

BASE = Path(__file__).resolve().parents[1]
DEFAULT_V8 = BASE / "data/actual-holder-entitlement-audit-20261208-v8"
DEFAULT_OUTPUT = BASE / "data/actual-holder-entitlement-audit-20261209-v10"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_terms_row(proof: dict, source: Path) -> dict:
    receipts = pd.read_csv(source / "document_receipts.csv", dtype=str).set_index("article_code")
    code = "CNI16448113"
    receipt = receipts.loc[code]
    text_path = source / "text" / f"{code}.txt"
    compact_text = "".join(text_path.read_text(encoding="utf-8").split())
    raw_sha, text_sha = digest(source / receipt.document_path), digest(text_path)
    doc = next(d for d in proof["documents"] if d["article_code"] == code)
    if raw_sha != doc["original_sha256"] or text_sha != doc["extracted_text_sha256"]:
        raise ValueError("000667 reform original identity is not bound")
    share = proof["holder_entitlement_per_10_existing_floating_shares"]
    if (share["capital_reserve_transfer_shares"], share["surplus_reserve_transfer_shares"], share["total_new_shares"]) != ("1.37", "2.50", "3.87"):
        raise ValueError("holder terms are ambiguous")
    source_proof = verify_source(source)
    if proof != source_proof:
        raise ValueError("proof does not reproduce from original issuer documents")
    # Keep the precise v8 literal_actual_holder_terms schema. This row adds the
    # evidenced holder-share fields only; cash receipt and delivery remain open.
    terms = [
        {"bonus": 0.137, "method": "literal_floating_A_holder_capital_reserve_transfer",
         "snippet": "全体流通股股东每10股转增1.37股", "printed_per_ten": "1.37", "printed_decimal_places": 2,
         "company_total_capital_is_not_holder_bonus": True},
        {"bonus": 0.25, "method": "literal_floating_A_holder_surplus_reserve_transfer",
         "snippet": "全体流通股股东每10股转增2.50股", "printed_per_ten": "2.50", "printed_decimal_places": 2,
         "company_total_capital_is_not_holder_bonus": True},
    ]
    if any("".join(t["snippet"].split()) not in compact_text for t in terms):
        raise ValueError("literal share snippets are not present in the extracted source")
    current_summary = {
        "actual_bonus": 0.387, "component_totals": [0.137, 0.25],
        "typed_component_ratios": {"capital_reserve_transfer": 0.137, "surplus_reserve_transfer": 0.25},
        "method": "explicit_current_floating_holder_parallel_components_sum_to_literal_aggregate",
        "printed_aggregate_per_ten": "3.87", "cash_and_delivery_terms_still_require_verification": True,
    }
    return {
        "instrument_id": "sz.000667", "trade_date": "2006-02-20", "previous_date": "2006-02-17",
        "previous_close": pd.NA, "close": pd.NA, "provider_reference": pd.NA, "effective_dates": "2006-02-17,2006-02-20",
        "article_code": code, "notice_date": "2006-02-16", "pdf_url": receipt.document_url,
        "pdf_sha256": raw_sha, "text_sha256": text_sha, "actual_floating_bonus": 0.387,
        "share_ratio_ambiguous": False, "whole_document_unambiguous_bonus": 0.387,
        "whole_document_share_ratio_ambiguous": False,
        "current_plan_summary_json": json.dumps(current_summary, ensure_ascii=False, separators=(",", ":")),
        "literal_share_terms_json": json.dumps(terms, ensure_ascii=False, separators=(",", ":")),
        "original_holder_stock_exclusions_json": "[]", "actual_holder_cash_verified": False,
        "cash_receipt_date_verified": False, "share_delivery_date_verified": False,
        "contemporaneous_download_receipt_proved": False, "may_use_as_order_time_evidence": False,
        "company_total_capital_is_not_holder_entitlement": True, "full_physical_account_admission": False,
    }


def run(v8=DEFAULT_V8, proof_path=DEFAULT_PROOF, source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
    if output.exists():
        raise FileExistsError(f"Use a fresh v10 output directory: {output}")
    decisions = pd.read_csv(v8 / "event_decisions.csv", dtype={"instrument_id": str, "trade_date": str})
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    updated = build_overlay(decisions, proof, source)
    old_terms_path = v8 / "literal_actual_holder_terms.csv"
    old_terms = pd.read_csv(old_terms_path, dtype={"instrument_id": str, "trade_date": str}, float_precision="round_trip")
    if len(old_terms.columns) != 26 or old_terms.instrument_id.eq("sz.000667").any():
        raise ValueError("v8 literal terms schema or base differs from expected")
    row = create_terms_row(proof, source)
    terms = pd.concat([old_terms, pd.DataFrame([row], columns=old_terms.columns)], ignore_index=True)
    if len(terms) != len(old_terms) + 1 or int((terms.instrument_id.eq("sz.000667") & terms.trade_date.eq("2006-02-20")).sum()) != 1:
        raise ValueError("literal holder terms did not append exactly one unique case")
    output.mkdir(parents=True)
    updated.to_csv(output / "event_decisions.csv", index=False)
    terms.to_csv(output / "literal_actual_holder_terms.csv", index=False)
    summary = {
        "schema": "actual_holder_entitlement_overlay_v10_v8_compatible",
        "events": len(updated), "decisions": updated.status.value_counts().to_dict(),
        "literal_holder_term_rows": len(terms), "added_verified_actual_holder_cases": 1,
        "changed_keys": [{"instrument_id": "sz.000667", "trade_date": "2006-02-20"}],
        "source_proof_sha256": digest(proof_path), "source_manifest_sha256": digest(source / "manifest.json"),
        "base_manifest_sha256": digest(v8 / "manifest.json"),
        "base_decisions_sha256": digest(v8 / "event_decisions.csv"),
        "base_literal_terms_sha256": digest(old_terms_path),
        "event_decision_columns_preserve_v8": list(decisions.columns),
        "literal_actual_holder_terms_columns_preserve_v8": list(old_terms.columns),
        "automatic_reference_overrides": 0, "physical_account_admission": False,
        "full_historical_wealth_certified": False, "new_fits": 0, "new_backtests": 0,
        "strategy_test_state": "SEALED",
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
    (output / "manifest.json").write_text(json.dumps({"files": files,
        "source_proof_sha256": summary["source_proof_sha256"], "source_manifest_sha256": summary["source_manifest_sha256"]}, indent=2) + "\n", encoding="utf-8")
    return updated, terms, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v8", type=Path, default=DEFAULT_V8)
    p.add_argument("--proof", type=Path, default=DEFAULT_PROOF)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    a = p.parse_args()
    _, _, summary = run(a.v8, a.proof, a.source, a.output)
    print(json.dumps(summary, ensure_ascii=False))
