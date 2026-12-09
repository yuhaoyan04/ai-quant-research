"""Idempotently overlay the verified 000667 share terms on the 189-case ledger."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_000667_holder_entitlement import verify_source

BASE = Path(__file__).resolve().parents[1]
DEFAULT_DECISIONS = BASE / "data/actual-holder-entitlement-audit-20261208-v8/event_decisions.csv"
DEFAULT_PROOF = BASE / "data/private-000667-holder-entitlement-20261209-v1/holder_entitlement.json"
DEFAULT_SOURCE = BASE / "data/remaining-legacy-cninfo-originals-20261208-v1"
DEFAULT_OUTPUT = BASE / "data/actual-holder-entitlement-audit-20261209-v9"
TARGET = ("sz.000667", "2006-02-20")
OLD_STATUS = "CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS"
NEW_STATUS = "UNAMBIGUOUS_FLOATING_SHARE_RATIO"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_overlay(decisions: pd.DataFrame, proof: dict, source: Path) -> pd.DataFrame:
    """Return a fresh overlay; an already-correct overlay is accepted unchanged."""
    if len(decisions) != 189 or decisions.duplicated(["instrument_id", "trade_date"]).any():
        raise ValueError("base must contain 189 unique event keys")
    if proof.get("issuer") != "sz000667" or proof.get("scope") != "historical_actual_floating_holder_share_entitlement_only":
        raise ValueError("wrong proof identity or scope")
    holder = proof["holder_entitlement_per_10_existing_floating_shares"]
    if (holder.get("capital_reserve_transfer_shares"), holder.get("surplus_reserve_transfer_shares"), holder.get("total_new_shares")) != ("1.37", "2.50", "3.87"):
        raise ValueError("ambiguous or inconsistent holder components")
    if holder.get("arithmetic") != "1.37 + 2.50 = 3.87":
        raise ValueError("holder arithmetic assertion missing")
    if (holder.get("record_date"), holder.get("credited_date"), holder.get("new_shares_first_listed_date")) != ("2006-02-17", "2006-02-20", "2006-02-20"):
        raise ValueError("holder dates do not match source proof")
    quote = proof.get("quote_treatment_separate_from_holder_entitlement", {})
    if quote.get("issuer_says_no_ex_rights_reference_price_calculated") is not True or quote.get("this_does_not_mean_zero_holder_share_entitlement") is not True:
        raise ValueError("quote treatment was conflated with holder shares")
    limitations = proof.get("limitations", {})
    if any(limitations.get(k) is not False for k in ["account_level_shares_or_fractional_rounding_certified", "individual_cash_receipt_certified", "full_historical_wealth_certified", "market_reference_or_price_adjustment_certified"]):
        raise ValueError("proof claims beyond share entitlement")
    # Re-derive after validating structure so inconsistent caller values fail
    # as ambiguity; a matching known file hash alone cannot establish a ratio.
    if proof != verify_source(source):
        raise ValueError("holder proof does not reproduce from source originals")

    receipts = pd.read_csv(source / "document_receipts.csv", dtype=str).set_index("article_code")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    docs = {d["article_code"]: d for d in proof.get("documents", [])}
    if set(docs) != {"CNI16360840", "CNI16448113"}:
        raise ValueError("expected exactly the bound cash and reform originals")
    for code, doc in docs.items():
        receipt = receipts.loc[code]
        file_sha = digest(source / receipt.document_path)
        text_sha = digest(source / "text" / f"{code}.txt")
        if (file_sha != receipt.document_sha256 or file_sha != manifest["files"][receipt.document_path]
                or text_sha != receipt.text_sha256 or text_sha != manifest["files"][f"text/{code}.txt"]
                or file_sha != doc["original_sha256"] or text_sha != doc["extracted_text_sha256"]):
            raise ValueError(f"source identity binding mismatch: {code}")

    mask = decisions.instrument_id.eq(TARGET[0]) & decisions.trade_date.eq(TARGET[1])
    if int(mask.sum()) != 1:
        raise ValueError("target must identify exactly one of the 189 original cases")
    out = decisions.copy(deep=True)
    row = out.loc[mask].iloc[0]
    additions = {
        "holder_ratio_per_existing_share": 0.387,
        "holder_capital_reserve_shares_per_10": "1.37",
        "holder_surplus_reserve_shares_per_10": "2.50",
        "holder_total_shares_per_10": "3.87",
        "holder_record_date": "2006-02-17",
        "holder_credit_date": "2006-02-20",
        "holder_new_shares_list_date": "2006-02-20",
        "holder_source_article_codes": "CNI16360840;CNI16448113",
        "holder_source_original_sha256": ";".join(d["original_sha256"] for d in proof["documents"]),
        "holder_source_text_sha256": ";".join(d["extracted_text_sha256"] for d in proof["documents"]),
        "issuer_quote_no_ex_reference_price": True,
        "quote_rule_is_not_zero_holder_shares": True,
        "full_historical_wealth_certified": False,
        "account_level_rounding_certified": False,
    }
    already = row.status == NEW_STATUS and all(c in out.columns and str(row[c]) == str(v) for c, v in additions.items())
    if row.status != OLD_STATUS and not already:
        raise ValueError("target status is neither the expected unresolved state nor this exact overlay")
    for col, value in additions.items():
        if col not in out:
            out[col] = pd.NA
        out.loc[mask, col] = value
    out.loc[mask, "status"] = NEW_STATUS
    out.loc[mask, "unambiguous_actual_bonus"] = 0.387
    out.loc[mask, "documents"] = 2
    out.loc[mask, "cash_and_delivery_terms_still_required"] = True
    # Any ambiguous rows stay unresolved. One overlay must change exactly one key.
    if len(out) != 189 or int(out.status.eq(NEW_STATUS).sum()) != int(decisions.status.eq(NEW_STATUS).sum()) + (0 if already else 1):
        raise ValueError("overlay changed an unexpected number of cases")
    return out


def run(decisions_path=DEFAULT_DECISIONS, proof_path=DEFAULT_PROOF, source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
    if output.exists():
        raise FileExistsError(f"Use a fresh v9 output directory: {output}")
    base = pd.read_csv(decisions_path, dtype={"instrument_id": str, "trade_date": str})
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    result = build_overlay(base, proof, source)
    output.mkdir(parents=True)
    result.to_csv(output / "event_decisions.csv", index=False)
    counts = result.status.value_counts().to_dict()
    summary = {
        "schema": "actual_holder_entitlement_overlay_v9",
        "events": len(result), "decisions": counts,
        "added_verified_actual_holder_cases": 1,
        "changed_keys": [{"instrument_id": TARGET[0], "trade_date": TARGET[1]}],
        "source_proof_sha256": digest(proof_path),
        "source_manifest_sha256": digest(source / "manifest.json"),
        "base_decisions_sha256": digest(decisions_path),
        "automatic_reference_overrides": 0,
        "physical_account_admission": False,
        "full_historical_wealth_certified": False,
        "new_fits": 0, "new_backtests": 0, "strategy_test_state": "SEALED",
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({"files": {p.name: digest(p) for p in output.iterdir()},
        "source_proof_sha256": summary["source_proof_sha256"], "source_manifest_sha256": summary["source_manifest_sha256"]}, indent=2) + "\n", encoding="utf-8")
    return result, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument("--proof", type=Path, default=DEFAULT_PROOF)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    _, summary = run(args.decisions, args.proof, args.source, args.output)
    print(json.dumps(summary, ensure_ascii=False))
