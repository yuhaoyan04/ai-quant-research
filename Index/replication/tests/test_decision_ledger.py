from hashlib import sha256

import pandas as pd
import pytest

from index_build.decision_ledger import assert_roster_matches_basket, verify_weekly_receipts
from index_build.governance import AdmissionError, INPUT_KINDS


def test_weekly_roster_cannot_keep_a_stock_removed_since_month_end():
    admitted = pd.Series([.6, .4], index=["retained", "incoming"])
    stale = pd.DataFrame({"benchmark_weight": [.6, .4]}, index=["retained", "removed"])
    with pytest.raises(AdmissionError, match="differs from the admitted weekly basket"):
        assert_roster_matches_basket("2024-08-12", stale, admitted)
    wrong_weights = pd.DataFrame({"benchmark_weight": [.7, .3]}, index=admitted.index)
    with pytest.raises(AdmissionError, match="differs from the admitted weekly basket"):
        assert_roster_matches_basket("2024-08-12", wrong_weights, admitted)
    assert_roster_matches_basket("2024-08-12", admitted.iloc[::-1].to_frame("benchmark_weight"), admitted)


def test_weekly_receipts_require_every_session_early_availability_and_original_bytes(tmp_path):
    path = tmp_path / "evidence.txt"
    path.write_text("archived input")
    digest = sha256(path.read_bytes()).hexdigest()
    receipt = tmp_path / "weekly.csv"
    rows = pd.DataFrame([{
        "execution_date": "2024-01-08", "order_at": "2024-01-08T09:30:00+08:00",
        "cutoff": "2024-01-08T09:20:00+08:00", "kind": kind,
        "event_at": "2024-01-05T15:00:00+08:00", "first_seen_at": "2024-01-05T17:00:00+08:00",
        "valid_until": "2024-01-09T00:00:00+08:00", "source_file": path.name, "source_sha256": digest,
    } for kind in sorted(INPUT_KINDS)])
    rows.to_csv(receipt, index=False)
    assert verify_weekly_receipts(receipt, tmp_path, ["2024-01-08"]) == sha256(receipt.read_bytes()).hexdigest()
    with pytest.raises(AdmissionError, match="calendar differs"):
        verify_weekly_receipts(receipt, tmp_path, ["2024-01-08", "2024-01-15"])
    late = rows.assign(first_seen_at="2024-01-08T09:21:00+08:00")
    late.to_csv(receipt, index=False)
    with pytest.raises(AdmissionError, match="after the cutoff"):
        verify_weekly_receipts(receipt, tmp_path, ["2024-01-08"])
    rows.to_csv(receipt, index=False)
    path.write_text("replaced input")
    with pytest.raises(AdmissionError, match="checksum mismatch"):
        verify_weekly_receipts(receipt, tmp_path, ["2024-01-08"])
