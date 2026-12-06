from hashlib import sha256
import json

import pandas as pd
import pytest

from index_build.governance import AdmissionError
from index_build.readiness_evidence import MEMBERS_FLAG, WEIGHTS_FLAG, apply_monthly_receipts


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_archive_flags_require_time_and_exact_used_weight_values(tmp_path):
    ledger = pd.DataFrame({"index_code": ["000852"], "signal_date": ["2024-05-31"],
                           "execution_date": ["2024-06-03"], "complete_weight_snapshot": True,
                           WEIGHTS_FLAG: False, MEMBERS_FLAG: False})
    weights = pd.DataFrame({"index_code": "000852", "weight_as_of": "2024-05-31",
                            "instrument_id": ["sh.600000", "sz.000001"], "weight_pct": [60., 40.]})
    vendor = tmp_path / "vendor_delivery_record.txt"
    vendor.write_text("Original provider delivery log for the test archive")

    def receipt(kind, contents, seen, reference):
        data = tmp_path / f"{kind}.csv"
        contents.to_csv(data, index=False)
        timing = tmp_path / f"{kind}.json"
        timing.write_text(json.dumps({"index_code": "000852", "reference_date": reference,
            "execution_date": "2024-06-03", "kind": kind, "first_observed_at": seen, "payload_sha256": digest(data),
            "source_url": "https://example.test/archive", "observation_basis": "provider delivery log",
            "evidence_file": vendor.name, "evidence_sha256": digest(vendor)}))
        return {"index_code": "000852", "execution_date": "2024-06-03", "kind": kind,
                "payload": data.name, "payload_sha256": digest(data), "timing_receipt": timing.name,
                "timing_receipt_sha256": digest(timing)}

    proper = weights[["instrument_id", "weight_pct"]]
    members = receipt("opening_membership", proper[["instrument_id"]], "2024-06-02T12:00:00+08:00", "2024-06-03")
    early = receipt("close_weights", proper, "2024-05-31T20:00:00+08:00", "2024-05-31")
    pd.DataFrame([members, early]).to_csv(tmp_path / "receipts.csv", index=False)
    repaired = apply_monthly_receipts(ledger, weights, tmp_path)
    assert repaired.at[0, WEIGHTS_FLAG] and repaired.at[0, MEMBERS_FLAG]
    assert not ledger.at[0, WEIGHTS_FLAG] and not ledger.at[0, MEMBERS_FLAG]

    dated = receipt("opening_membership", proper.assign(index_code="000852", effective_date="2024-06-03"),
                    "2024-06-02T12:00:00+08:00", "2024-06-03")
    pd.DataFrame([dated, early]).to_csv(tmp_path / "receipts.csv", index=False)
    assert apply_monthly_receipts(ledger, weights, tmp_path).at[0, MEMBERS_FLAG]
    wrong_date = receipt("opening_membership", proper.assign(index_code="000852", effective_date="2024-06-04"),
                         "2024-06-02T12:00:00+08:00", "2024-06-03")
    pd.DataFrame([wrong_date, early]).to_csv(tmp_path / "receipts.csv", index=False)
    with pytest.raises(AdmissionError, match="metadata disagrees"):
        apply_monthly_receipts(ledger, weights, tmp_path)
    members = receipt("opening_membership", proper[["instrument_id"]],
                      "2024-06-02T12:00:00+08:00", "2024-06-03")

    late = receipt("close_weights", proper, "2024-06-03T09:15:00+08:00", "2024-05-31")
    pd.DataFrame([members, late]).to_csv(tmp_path / "receipts.csv", index=False)
    with pytest.raises(AdmissionError, match="late timing"):
        apply_monthly_receipts(ledger, weights, tmp_path)
    different = receipt("close_weights", proper.assign(weight_pct=[40., 60.]),
                        "2024-05-31T20:00:00+08:00", "2024-05-31")
    pd.DataFrame([members, different]).to_csv(tmp_path / "receipts.csv", index=False)
    with pytest.raises(AdmissionError, match="monthly values"):
        apply_monthly_receipts(ledger, weights, tmp_path)
