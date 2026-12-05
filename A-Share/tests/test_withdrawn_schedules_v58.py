from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_entitlement_registry_v56 import withdrawn_schedule_key


def row():
    return dict(
        code="sh.600157",
        record_date="2024-08-23",
        ex_date="2024-08-26",
        notice_date="2024-08-21",
        effect="withdraw_implementation_before_record",
        pdf_path="issuer.pdf",
        pdf_sha256="preserved_primary_sha",
    )


def test_pre_record_schedule_withdrawal_does_not_cancel_a_later_real_distribution():
    r = row()
    assert withdrawn_schedule_key(r) == ("sh.600157", "2024-08-26")
    assert withdrawn_schedule_key(r) != ("sh.600157", "2024-11-15")


@pytest.mark.parametrize(
    "change",
    [
        {"notice_date": "2024-08-23"},
        {"notice_date": "2024-08-26"},
        {"pdf_path": ""},
        {"pdf_sha256": ""},
        {"effect": "delay_payment_after_record"},
    ],
)
def test_missing_proof_or_already_vested_entitlement_cannot_be_erased(change):
    with pytest.raises(ValueError):
        withdrawn_schedule_key(row() | change)
