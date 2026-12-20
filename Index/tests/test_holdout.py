import json
import pandas as pd
import pytest
from index_research.holdout import check_attempt, check_warmup, write_new
from index_research.ingestion import digest


def registered(tmp_path):
    ledger = tmp_path / "development.csv"
    pd.DataFrame(
        [
            dict(
                strategy="hgb_mean_fee_only",
                trade_date="2024-12-31",
                nav=100.0,
                fees_cny=0.1,
                prior_stock_cny=90.0,
                prior_cash_cny=10.0,
            )
        ]
    ).to_csv(ledger, index=False)
    write_new(
        tmp_path / "protocol.json",
        dict(
            candidate="hgb_mean_fee_only",
            candidate_count=1,
            development_ledger=str(ledger),
            file_sha256={str(ledger): digest(ledger)},
        ),
    )
    write_new(
        tmp_path / "attempt.json",
        dict(
            attempt=1,
            protocol_sha256=digest(tmp_path / "protocol.json"),
            test_based_tuning_allowed=False,
        ),
    )
    return ledger


def test_frozen_evaluation_rejects_tampered_inputs_and_duplicate_registration(tmp_path):
    ledger = registered(tmp_path)
    assert check_attempt(tmp_path)["candidate_count"] == 1
    with pytest.raises(FileExistsError):
        write_new(tmp_path / "attempt.json", {})
    ledger.write_text("tampered")
    with pytest.raises(ValueError, match="input changed"):
        check_attempt(tmp_path)


def test_warmup_rejects_different_opening_state_before_evaluation(tmp_path):
    ledger = registered(tmp_path)
    rows = pd.read_csv(ledger)
    rows.loc[0, "nav"] += 1.0
    with pytest.raises(ValueError, match="continuation differs"):
        check_warmup(rows, tmp_path)
    assert not (tmp_path / "warmup_check.json").exists()
    rows.loc[0, "nav"] -= 1.0
    check_warmup(rows, tmp_path)
    assert json.loads((tmp_path / "warmup_check.json").read_text())[
        "check_before_evaluation"
    ]
