"""Verify point-in-time input receipts against the weekly order calendar."""

from datetime import time
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .governance import AdmissionError, assert_basket, assert_decision_inputs, read_archive, utc
from .readiness_evidence import checked_file
from .weekly_enhancement import WEEKLY, rebalance_dates


NATIVE_BASKETS = "verified_native_opening_weights.parquet"
NATIVE_DIGEST = "native_opening_weights_sha256"


def weekly_input_proof(calendar_path, readiness, ledger, files, first, last):
    if ledger is None or files is None or not ledger.is_file() or not files.is_dir():
        raise AdmissionError("A weekly receipt ledger and its archived files are required")
    payload = calendar_path.read_bytes()
    calendar = pd.Index(pd.read_csv(BytesIO(payload), dtype=str).trade_date)
    scoped = calendar[(calendar >= first) & (calendar <= last)]
    if scoped.empty:
        raise AdmissionError("The exchange calendar does not cover the study dates")
    expected = rebalance_dates(calendar, scoped[0], scoped[-1])
    readiness_bytes = readiness.read_bytes()
    proof = {"calendar_sha256": sha256(payload).hexdigest(),
             "readiness_sha256": sha256(readiness_bytes).hexdigest(),
             "weekly_receipts_sha256": verify_weekly_receipts(ledger, files, expected)}
    archive = read_archive(readiness_bytes)
    selected = archive.loc[archive.index_code.eq(WEEKLY.index_code) & archive.execution_date.between(scoped[0], scoped[-1])]
    if "weight_basis" in selected and selected.weight_basis.eq("issuer_next_open").any():
        if NATIVE_DIGEST not in selected:
            raise AdmissionError("Native opening monthly entries lack an approved input digest")
        claims = selected.loc[selected.weight_basis.eq("issuer_next_open"), NATIVE_DIGEST]
        if claims.isna().any() or claims.nunique() != 1:
            raise AdmissionError("Native opening monthly entries require one approved input digest")
        expected_hash = claims.iloc[0]
        checked_file(readiness.resolve().parent, NATIVE_BASKETS, expected_hash)
        proof[NATIVE_DIGEST] = expected_hash
    return calendar, expected, proof


def verify_weekly_receipts(ledger: Path, files: Path, expected_dates) -> str:
    payload = ledger.read_bytes()
    rows = pd.read_csv(BytesIO(payload), dtype=str)
    keys = {"execution_date", "order_at", "cutoff", "source_file", "source_sha256"}
    dates = set(expected_dates)
    if not dates or not keys.issubset(rows) or rows[list(keys)].isna().any().any() or set(rows.execution_date) != dates:
        raise AdmissionError("The decision receipt calendar differs from the required weekly calendar")
    files = files.resolve()
    verified = {}
    shanghai = ZoneInfo("Asia/Shanghai")
    for day, group in rows.groupby("execution_date", sort=True):
        if group.order_at.nunique() != 1 or group.cutoff.nunique() != 1:
            raise AdmissionError(f"Conflicting order or cutoff timestamps on {day}")
        order = utc(group.order_at.iloc[0]).astimezone(shanghai)
        if order.date().isoformat() != day or order.time() != time(9, 30):
            raise AdmissionError(f"The decision on {day} must use the scheduled 09:30 Shanghai opening mark")
        assert_decision_inputs(group, order, group.cutoff.iloc[0])
        for row in group.itertuples(index=False):
            source = (files / str(row.source_file)).resolve()
            if not source.is_relative_to(files) or not source.is_file():
                raise AdmissionError(f"Missing receipt bytes for {row.kind} on {day}")
            if source not in verified:
                with source.open("rb") as file:
                    verified[source] = file_digest(file, "sha256").hexdigest()
            if verified[source] != row.source_sha256:
                raise AdmissionError(f"Receipt checksum mismatch for {row.kind} on {day}")
    return sha256(payload).hexdigest()


def verified_weekly_baskets(ledger: Path, files: Path, receipt_digest: str) -> dict:
    """Read the actual basket values bound to the admitted weekly receipts."""
    payload = ledger.read_bytes()
    if sha256(payload).hexdigest() != receipt_digest:
        raise AdmissionError("Weekly receipt bytes changed after verification")
    rows = pd.read_csv(BytesIO(payload), dtype=str)
    baskets = {}
    for day, group in rows.groupby("execution_date"):
        parcels = {}
        for row in group.loc[group.kind.isin(["membership", "weights"])].itertuples(index=False):
            source = checked_file(files.resolve(), row.source_file, row.source_sha256)
            parcels[row.kind] = json.loads(source.read_bytes())
        weights = pd.DataFrame(parcels["weights"])
        assert_basket(weights, pd.Series(parcels["membership"], dtype=str))
        baskets[day] = weights.set_index("security_id").weight.astype(float)
    return baskets


def assert_roster_matches_basket(day, roster, admitted):
    candidate = roster["benchmark_weight"]
    if (not candidate.index.is_unique or set(candidate.index) != set(admitted.index)
            or not np.allclose(candidate, admitted.reindex(candidate.index), atol=1e-8, rtol=0)):
        raise AdmissionError(f"The replay roster differs from the admitted weekly basket on {day}")
