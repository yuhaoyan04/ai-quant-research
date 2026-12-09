import importlib.util
import json
from pathlib import Path
import hashlib

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "enhancement/scripts/overlay_000667_entitlement_v10.py"
SPEC = importlib.util.spec_from_file_location("overlay_000667_entitlement_v10", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)
from holder_entitlement_fixture import synthetic_decisions, synthetic_source


TERMS_COLUMNS = [
    "instrument_id", "trade_date", "previous_date", "previous_close", "close", "provider_reference", "effective_dates",
    "article_code", "notice_date", "pdf_url", "pdf_sha256", "text_sha256", "actual_floating_bonus", "share_ratio_ambiguous",
    "whole_document_unambiguous_bonus", "whole_document_share_ratio_ambiguous", "current_plan_summary_json", "literal_share_terms_json",
    "original_holder_stock_exclusions_json", "actual_holder_cash_verified", "cash_receipt_date_verified", "share_delivery_date_verified",
    "contemporaneous_download_receipt_proved", "may_use_as_order_time_evidence", "company_total_capital_is_not_holder_entitlement",
    "full_physical_account_admission",
]


def synthetic_v8(root):
    v8 = root / "v8"
    v8.mkdir()
    synthetic_decisions().to_csv(v8 / "event_decisions.csv", index=False)
    row = {c: None for c in TERMS_COLUMNS}
    row.update(instrument_id="sh.600999", trade_date="2006-01-03", actual_floating_bonus=0.1,
               literal_share_terms_json="[]", original_holder_stock_exclusions_json="[]")
    pd.DataFrame([row], columns=TERMS_COLUMNS).to_csv(v8 / "literal_actual_holder_terms.csv", index=False)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in v8.iterdir()}
    (v8 / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    return v8


def proof_packet(tmp_path):
    source = synthetic_source(tmp_path)
    proof = MOD.verify_source(source)
    proof_path = tmp_path / "holder_proof.json"
    proof_path.write_text(json.dumps(proof, ensure_ascii=False), encoding="utf-8")
    return source, proof, proof_path


def test_v10_keeps_v8_columns_and_appends_one_literal_holder_record(tmp_path):
    v8 = synthetic_v8(tmp_path)
    source, proof, proof_path = proof_packet(tmp_path)
    out = tmp_path / "v10"
    MOD.run(v8=v8, proof_path=proof_path, source=source, output=out)
    base_e = pd.read_csv(v8 / "event_decisions.csv")
    base_l = pd.read_csv(v8 / "literal_actual_holder_terms.csv")
    e = pd.read_csv(out / "event_decisions.csv", dtype={"instrument_id": str, "trade_date": str})
    l = pd.read_csv(out / "literal_actual_holder_terms.csv", dtype={"instrument_id": str, "trade_date": str})
    assert len(e) == 189 and len(l) == len(base_l) + 1
    assert list(e.columns[:len(base_e.columns)]) == list(base_e.columns)
    assert list(l.columns) == list(base_l.columns)
    assert int((l.instrument_id.eq("sz.000667") & l.trade_date.eq("2006-02-20")).sum()) == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["files"]["literal_actual_holder_terms.csv"] == MOD.digest(out / "literal_actual_holder_terms.csv")


def test_schema_row_refuses_ambiguous_component_amounts(tmp_path):
    source, proof, _ = proof_packet(tmp_path)
    proof["holder_entitlement_per_10_existing_floating_shares"]["total_new_shares"] = "3.88"
    with pytest.raises(ValueError, match="ambiguous"):
        MOD.create_terms_row(proof, source)
