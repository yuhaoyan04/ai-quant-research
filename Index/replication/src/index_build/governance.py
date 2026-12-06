"""Admission checks for point-in-time index research and sealed evaluations."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
import pandas as pd


READINESS_FLAGS = {
    "complete_weight_snapshot": "weights_complete",
    "weight_publication_before_execution_verified": "published_pre_order",
    "execution_membership_verified": "membership_verified",
    "price_checks_passed": "valuation_verified",
}
INDEX_NAMES = {"000300": "沪深300", "000852": "中证1000"}
INPUT_KINDS = frozenset(("membership", "weights", "features", "risk", "liquidity"))
RAW_DIGEST = re.compile(r"[0-9a-f]{64}")


class AdmissionError(ValueError):
    """A required fact is missing, contradictory or unavailable at decision time."""


def audit_archive(path: Path) -> dict:
    payload = path.read_bytes()
    frame = read_archive(payload)
    results = []
    for code, group in frame.groupby("index_code", sort=True):
        eligible = int(group[list(READINESS_FLAGS)].all(axis=1).sum())
        results.append({
            "code": code,
            "name": INDEX_NAMES.get(code, code),
            "first_execution": group.execution_date.min(),
            "last_execution": group.execution_date.max(),
            "scheduled": len(group),
            "eligible": eligible,
            "status": "ready" if eligible == len(group) else "blocked",
            **{label: int(group[flag].sum()) for flag, label in READINESS_FLAGS.items()},
        })
    return {"archive_sha256": sha256(payload).hexdigest(), "indices": results}


def require_archive_coverage(path: Path, index_code: str, first: str, last: str, *, calendar_path: Path) -> None:
    """Require every month-end anchor used in the requested history."""
    calendar = pd.read_csv(calendar_path, dtype=str).trade_date
    if (calendar.isna().any() or not calendar.is_monotonic_increasing or not calendar.is_unique
            or first not in set(calendar) or last not in set(calendar) or first > last):
        raise AdmissionError("The exchange calendar does not cover the requested research sessions")
    schedule = pd.DataFrame({"signal_date": calendar.shift(), "execution_date": calendar})
    month_boundary = schedule.signal_date.notna() & schedule.signal_date.str[:7].ne(schedule.execution_date.str[:7])
    expected = schedule.loc[month_boundary & schedule.execution_date.str[:7].between(first[:7], last[:7])]
    if expected.empty or expected.execution_date.iloc[0][:7] != first[:7]:
        raise AdmissionError("The exchange calendar is missing the first required month-end anchor")
    ledger = read_archive(path.read_bytes())
    scoped = ledger.loc[ledger.index_code.eq(index_code)].set_index("execution_date")
    aligned = expected.join(scoped.drop(columns="signal_date"), on="execution_date").set_index("execution_date")
    recorded = scoped.signal_date.reindex(aligned.index)
    if not recorded.eq(aligned.signal_date).all():
        raise AdmissionError(f"Incomplete month-end calendar for {index_code} in {first}–{last}")
    unmet = (~aligned[list(READINESS_FLAGS)]).sum()
    if unmet.any():
        missing = ", ".join(f"{READINESS_FLAGS[key]}={count}" for key, count in unmet.items() if count)
        raise AdmissionError(f"Incomplete rebalance evidence for {index_code} in {first}–{last} ({missing})")


def read_archive(payload: bytes) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(payload), dtype={"index_code": str, **dict.fromkeys(READINESS_FLAGS, str)})
    required = {"index_code", "signal_date", "execution_date", *READINESS_FLAGS}
    if frame.empty or not required.issubset(frame) or frame.duplicated(["index_code", "execution_date"]).any():
        raise AdmissionError("A non-empty, unique rebalance ledger with all evidence flags is required")
    flags = frame[list(READINESS_FLAGS)].apply(lambda c: c.str.lower().map({"true": True, "false": False}))
    signal = pd.to_datetime(frame.signal_date, format="%Y-%m-%d", errors="coerce")
    execution = pd.to_datetime(frame.execution_date, format="%Y-%m-%d", errors="coerce")
    if (flags.isna().any().any() or not frame.index_code.str.fullmatch(r"\d{6}").fillna(False).all()
            or signal.isna().any() or execution.isna().any() or (signal >= execution).any()):
        raise AdmissionError("Invalid or missing dates or evidence flags")
    frame[list(READINESS_FLAGS)] = flags.astype(bool)
    return frame


def utc(value) -> datetime:
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError as error:
        raise AdmissionError(f"Invalid UTC timestamp: {value}") from error
    if stamp.tzinfo is None:
        raise AdmissionError("Evidence timestamps must have an explicit UTC offset")
    return stamp.astimezone(timezone.utc)


def assert_decision_inputs(rows: pd.DataFrame, order_at, commit_cutoff) -> None:
    """Gate one intended order using both event time and observed receipt time."""
    order, cutoff = utc(order_at), utc(commit_cutoff)
    if cutoff >= order:
        raise AdmissionError("The decision cutoff must precede order submission")
    required = {"kind", "event_at", "first_seen_at", "source_sha256", "valid_until"}
    if (not required.issubset(rows) or frozenset(rows.kind) != INPUT_KINDS
            or rows.kind.duplicated().any()):
        raise AdmissionError("Each decision must provide exactly one record for each required input")
    for row in rows.itertuples(index=False):
        if not RAW_DIGEST.fullmatch(str(row.source_sha256)):
            raise AdmissionError(f"Missing an evidence digest for {row.kind}")
        received = utc(row.first_seen_at)
        event = utc(row.event_at)
        if received >= cutoff:
            raise AdmissionError(f"{row.kind} reached the system after the cutoff")
        if row.kind in {"membership", "weights"}:
            if not event <= order < utc(row.valid_until):
                raise AdmissionError(f"{row.kind} is not valid at execution")
        elif event > received:
            raise AdmissionError(f"{row.kind} describes a fact after its recorded receipt")


def assert_basket(weights: pd.DataFrame, membership: pd.Series) -> None:
    """Reconcile with the independent membership file using stable security identifiers."""
    if not {"security_id", "weight"}.issubset(weights) or weights.empty or membership.empty:
        raise AdmissionError("Both the effective membership and weight files are required")
    ids = weights.security_id
    valid_ids = lambda values: values.notna().all() and values.astype(str).str.strip().ne("").all()
    if not valid_ids(ids) or not valid_ids(membership) or ids.duplicated().any() or membership.duplicated().any():
        raise AdmissionError("Missing or duplicate stable security identifier")
    if set(ids) != set(membership):
        raise AdmissionError("The weights do not match the contemporaneous membership")
    amounts = pd.to_numeric(weights.weight, errors="coerce").to_numpy()
    if not np.isfinite(amounts).all() or (amounts <= 0).any() or abs(amounts.sum() - 1) > 1e-8:
        raise AdmissionError("The submitted basket must already have positive normalized weights")


def assert_marks(held: pd.Series, marks: pd.DataFrame, close_at) -> None:
    """Require an auditable mark or cash resolution for every retained position."""
    fields = {"security_id", "status", "marked_fen", "known_at", "source_sha256"}
    amount_held = pd.to_numeric(held, errors="coerce")
    if (held.index.has_duplicates or held.index.hasnans or not np.isfinite(amount_held).all()
            or amount_held.lt(0).any() or not fields.issubset(marks) or marks.security_id.duplicated().any()):
        raise AdmissionError("Invalid held positions or valuation evidence")
    book = marks.set_index("security_id").reindex(held.index[amount_held.ne(0)])
    amount = pd.to_numeric(book.marked_fen, errors="coerce")
    cutoff = utc(close_at)
    if (not book.status.isin(["quoted", "documented_suspension", "delisting_cash"]).all()
            or not np.isfinite(amount).all() or amount.lt(0).any()
            or amount[book.status.ne("delisting_cash")].le(0).any()
            or not book.source_sha256.map(lambda x: bool(RAW_DIGEST.fullmatch(str(x)))).all()
            or any(utc(x) > cutoff for x in book.known_at)):
        raise AdmissionError("A retained position is missing a usable valuation or delisting resolution")


def training_mask(labels: pd.DataFrame, validation_start, calendar, embargo: int = 0) -> pd.Series:
    """Purge by label resolution, vendor availability and the specified trading calendar."""
    if not isinstance(embargo, int) or embargo < 0:
        raise AdmissionError("Embargo must be a non-negative number of trading sessions")
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar))
    if sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise AdmissionError("A strictly ordered exchange calendar is required")
    start = pd.Timestamp(validation_start)
    if start not in sessions or sessions.get_loc(start) < embargo:
        raise AdmissionError("The validation boundary needs preceding embargo sessions")
    cutoff = sessions[sessions.get_loc(start) - embargo]
    signal = pd.to_datetime(labels.signal_date, format="%Y-%m-%d")
    end = pd.to_datetime(labels.label_end, format="%Y-%m-%d")
    available = pd.to_datetime(labels.label_available_date, format="%Y-%m-%d")
    if not signal.isin(sessions).all() or not end.isin(sessions).all() or (end < signal).any() or (available < end).any():
        raise AdmissionError("Invalid signal or label chronology")
    # Unknown vendor availability is never a mature training observation.
    return signal.lt(cutoff) & end.lt(cutoff) & available.lt(cutoff)


def seal_attempt(ledger: Path, *, stream: str, first: str, last: str, protocol_sha256: str,
                 frozen_at: str, archive_ready: bool) -> None:
    """Reserve a sealed window before outcome access, atomically across processes."""
    begin, end = date.fromisoformat(first), date.fromisoformat(last)
    frozen = utc(frozen_at)
    if (not archive_ready or not stream.strip() or not RAW_DIGEST.fullmatch(protocol_sha256)
            or begin > end or frozen.date() >= begin or frozen > datetime.now(timezone.utc)):
        raise AdmissionError("A ready ledger and a prospectively frozen protocol are required")
    with sqlite3.connect(ledger, isolation_level=None) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS attempts
            (stream TEXT, first TEXT, last TEXT, protocol_sha256 TEXT, frozen_at TEXT,
             PRIMARY KEY (stream, first, last))""")
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute(
            "SELECT 1 FROM attempts WHERE stream = ? AND first <= ? AND last >= ?",
            (stream, last, first),
        ).fetchone():
            connection.rollback()
            raise AdmissionError("Overlapping sealed window has already been reserved")
        connection.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?)",
                           (stream, first, last, protocol_sha256, frozen.isoformat()))
        connection.commit()


def reserve_frozen_window(protocol: Path, registered_sha256: str, readiness: Path, ledger: Path) -> None:
    """Reserve only the committed interval and only after its input coverage is admitted."""
    payload = protocol.read_bytes()
    if sha256(payload).hexdigest() != registered_sha256:
        raise AdmissionError("The protocol differs from its preregistered hash")
    spec = json.loads(payload)
    frame = read_archive(readiness.read_bytes())
    in_scope = frame.loc[frame.index_code.eq(spec["index_code"])
                         & frame.execution_date.between(spec["first"], spec["last"])]
    dates = sorted(in_scope.execution_date)
    if not dates or dates != spec["scheduled_rebalances"]:
        raise AdmissionError("The observed schedule differs from the frozen rebalance calendar")
    if not in_scope[list(READINESS_FLAGS)].to_numpy().all():
        raise AdmissionError("The frozen interval lacks an admitted rebalance ledger")
    if spec["first"] <= spec["last_previously_seen"]:
        raise AdmissionError("The proposed interval overlaps previously inspected dates")
    seal_attempt(ledger, stream=spec["index_code"], first=spec["first"], last=spec["last"],
                 protocol_sha256=registered_sha256, frozen_at=spec["frozen_at"], archive_ready=True)


def main():
    parser = argparse.ArgumentParser(description="Audit archived rebalance readiness without reading returns.")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    result = audit_archive(args.ledger)
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    if args.require_ready and any(row["status"] == "blocked" for row in result["indices"]):
        parser.exit(2, "Formal replay is blocked by missing rebalance evidence.\n")


def reserve_main():
    parser = argparse.ArgumentParser(description="Reserve a preregistered evaluation without opening returns.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--registered-sha256", required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    try:
        reserve_frozen_window(args.protocol, args.registered_sha256, args.readiness, args.ledger)
    except AdmissionError as error:
        parser.exit(2, f"{error}\n")
    print("Evaluation window reserved.")


if __name__ == "__main__":
    main()
