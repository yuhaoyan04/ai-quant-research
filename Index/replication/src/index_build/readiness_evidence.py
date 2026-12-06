"""Promote archive flags only when dated receipts identify the basket in use."""

from hashlib import file_digest
import json

import numpy as np
import pandas as pd

from .governance import AdmissionError, utc


WEIGHTS_FLAG = "weight_publication_before_execution_verified"
MEMBERS_FLAG = "execution_membership_verified"


def checked_file(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise AdmissionError(f"Evidence file is outside the archive or missing: {relative}")
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != expected:
            raise AdmissionError(f"Evidence checksum mismatch: {relative}")
    return path


def apply_monthly_receipts(ledger, weights, archive):
    """Use signed-off exports with independently archived timestamp evidence.

    Exports may be normalized from the originals; the archive review must attest
    that normalization and the observed-at timestamp. A close-weight receipt
    can only certify the exact close weights the monthly roster consumes.
    """
    archive = archive.resolve()
    fields = {"index_code", "execution_date", "kind", "payload", "payload_sha256",
              "timing_receipt", "timing_receipt_sha256"}
    receipts = pd.read_csv(archive / "receipts.csv", dtype=str)
    if (not fields.issubset(receipts) or receipts[list(fields)].isna().any(axis=None)
            or receipts.duplicated(["index_code", "execution_date", "kind"]).any()):
        raise AdmissionError("Expected one complete receipt per index, execution date and evidence kind")
    result = ledger.set_index(["index_code", "execution_date"], verify_integrity=True).copy()
    baskets = weights.groupby(["index_code", "weight_as_of"])
    for row in receipts.itertuples(index=False):
        key = row.index_code, row.execution_date
        if key not in result.index or row.kind not in {"close_weights", "opening_membership"}:
            raise AdmissionError(f"Unknown archive date or receipt kind: {key} {row.kind}")
        schedule = result.loc[key]
        if not schedule.complete_weight_snapshot or (key[0], schedule.signal_date) not in baskets.groups:
            raise AdmissionError(f"No selected weight basket for {key}")
        payload_path = checked_file(archive, row.payload, row.payload_sha256)
        timing_path = checked_file(archive, row.timing_receipt, row.timing_receipt_sha256)
        timing = json.loads(timing_path.read_bytes())
        cut = utc(f"{row.execution_date}T09:15:00+08:00")
        reference = schedule.signal_date if row.kind == "close_weights" else row.execution_date
        if (timing.get("payload_sha256") != row.payload_sha256 or timing.get("index_code") != key[0]
                or timing.get("execution_date") != key[1] or timing.get("reference_date") != reference
                or timing.get("kind") != row.kind or not timing.get("source_url")
                or not timing.get("observation_basis") or not timing.get("evidence_file")
                or utc(timing.get("first_observed_at")) >= cut):
            raise AdmissionError(f"Missing, misdated or late timing evidence for {key} {row.kind}")
        checked_file(archive, timing["evidence_file"], timing.get("evidence_sha256"))
        if row.kind == "close_weights" and utc(timing["first_observed_at"]) < utc(f"{reference}T15:00:00+08:00"):
            raise AdmissionError(f"Closing weights observed before the reference close: {key}")
        supplied = pd.read_csv(payload_path, dtype={"instrument_id": str, "index_code": str, "effective_date": str})
        if ("instrument_id" not in supplied or supplied.instrument_id.isna().any()
                or supplied.instrument_id.duplicated().any()):
            raise AdmissionError(f"Expected unique equity IDs for {key}")
        actual = baskets.get_group((key[0], reference if row.kind == "close_weights" else schedule.signal_date))
        actual = actual.set_index("instrument_id", verify_integrity=True)
        supplied = supplied.set_index("instrument_id")
        if set(supplied.index) != set(actual.index):
            raise AdmissionError(f"Receipt membership differs from the selected monthly basket on {key[1]}")
        if row.kind == "close_weights":
            if "weight_pct" not in supplied:
                raise AdmissionError(f"Weight receipt has no percentages for {key}")
            pct = pd.to_numeric(supplied.weight_pct.reindex(actual.index), errors="coerce")
            if not np.allclose(pct, actual.weight_pct, atol=1e-7, rtol=0):
                raise AdmissionError(f"Weight receipt differs from the selected monthly values on {key[1]}")
            result.at[key, WEIGHTS_FLAG] = True
        else:
            for field, expected in (("index_code", key[0]), ("effective_date", key[1])):
                if field in supplied and not supplied[field].astype(str).eq(expected).all():
                    raise AdmissionError(f"Membership metadata disagrees with the execution on {key}")
            result.at[key, MEMBERS_FLAG] = True
    return result.reset_index().reindex(columns=ledger.columns)
