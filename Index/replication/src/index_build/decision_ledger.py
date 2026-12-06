"""Verify point-in-time input receipts against the weekly order calendar."""

from datetime import time
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .governance import AdmissionError, assert_decision_inputs, utc
from .weekly_enhancement import rebalance_dates


def weekly_input_proof(calendar_path, readiness, ledger, files, first, last):
    if ledger is None or files is None or not ledger.is_file() or not files.is_dir():
        raise AdmissionError("A weekly receipt ledger and its archived files are required")
    payload = calendar_path.read_bytes()
    calendar = pd.Index(pd.read_csv(BytesIO(payload), dtype=str).trade_date)
    scoped = calendar[(calendar >= first) & (calendar <= last)]
    if scoped.empty:
        raise AdmissionError("The exchange calendar does not cover the study dates")
    expected = rebalance_dates(calendar, scoped[0], scoped[-1])
    proof = {"calendar_sha256": sha256(payload).hexdigest(),
             "readiness_sha256": sha256(readiness.read_bytes()).hexdigest(),
             "weekly_receipts_sha256": verify_weekly_receipts(ledger, files, expected)}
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
