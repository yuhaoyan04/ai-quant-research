from pathlib import Path

import pandas as pd


def test_complete_reconstruction_inputs_do_not_imply_timed_trade_admission(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "enhancement/scripts"))
    from audit_admission_blockers import blockers

    calendar = tmp_path / "readiness.csv"
    rows = pd.DataFrame({"index_code": ["000852", "000852"], "signal_date": ["2024-05-31", "2024-06-28"],
                         "execution_date": ["2024-06-03", "2024-07-01"], "complete_weight_snapshot": True,
                         "weight_publication_before_execution_verified": [False, True],
                         "execution_membership_verified": [False, True], "price_checks_passed": True,
                         "source": "test", "source_path": "test.csv"})
    rows.to_csv(calendar, index=False)
    periods, summary = blockers(calendar)
    assert summary["periods"] == 2 and summary["complete_reconstruction_inputs"] == 2
    assert summary["admitted"] == 1
    assert summary["auction_coverage_is_part_of_this_counter"] is False
    assert periods.admission_passed.tolist() == [False, True]
    assert "missing_pre_order_availability_evidence" in periods.unmet_conditions.iloc[0]
