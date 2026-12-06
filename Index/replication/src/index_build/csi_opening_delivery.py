"""Validate original CSI next-opening workbooks and their delivery evidence."""

from datetime import date, datetime
from hashlib import md5, sha256
import json
import re
from pathlib import PurePosixPath
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import xlrd

from .governance import AdmissionError, utc
from .readiness_evidence import checked_file


SHANGHAI = ZoneInfo("Asia/Shanghai")
BASKET_SIZES = {"000300": 300, "000852": 1000}
FIELDS = ("effective date", "index code", "constituent code", "exchange",
          "reference open price for next trading day", "market cap in index", "weight(%)")


def decode_opening_workbook(name, workbook, flag, index_code, effective_date, sessions):
    """Read the BOD basket, with the flag's embedded file identity and generation time."""
    lines = flag.decode("ascii").splitlines()
    if not lines:
        raise AdmissionError("Empty CSI delivery flag")
    header = lines[0]
    fields = [item.strip() for item in header.split("|")]
    if (len(fields) < 6 or fields[0] != name or fields[1] != str(len(workbook))
            or not re.fullmatch(r"[a-fA-F0-9]{32}", fields[5])
            or md5(workbook, usedforsecurity=False).hexdigest() != fields[5].lower()):
        raise AdmissionError("CSI flag disagrees with the original workbook name, size or checksum")
    if not re.fullmatch(r"\d{8}", fields[2]) or not re.fullmatch(r"\d{6}", fields[3]):
        raise AdmissionError("CSI flag has an invalid date or clock")
    generated = datetime.strptime(fields[2] + fields[3], "%Y%m%d%H%M%S").replace(tzinfo=SHANGHAI)
    prior = generated.date().isoformat()
    effective = date.fromisoformat(effective_date)
    if (not re.fullmatch(rf"{index_code}weightnextday{fields[2]}\.xls", name)
            or prior not in sessions or effective_date not in sessions
            or sessions.get_loc(effective_date) - sessions.get_loc(prior) != 1):
        raise AdmissionError("CSI production date and next-opening effective session disagree")
    book = xlrd.open_workbook(file_contents=workbook).sheet_by_name("Index Constituents Data")
    if fields[4] != str(book.nrows) or book.nrows != BASKET_SIZES[index_code] + 1:
        raise AdmissionError("CSI flag or index count disagrees with the number of constituent rows")
    names = [value.splitlines()[-1].strip().casefold() if value else "" for value in book.row_values(0)]
    if any(names.count(field) != 1 for field in FIELDS):
        raise AdmissionError("Expected the original CSI next-opening worksheet")
    values = pd.DataFrame({field: book.col_values(names.index(field), 1) for field in FIELDS})
    if not values["index code"].eq(index_code).all() or not values["effective date"].eq(effective.isoformat()).all():
        raise AdmissionError("Mixed index codes or effective dates in the workbook")
    code = values["constituent code"].astype(str)
    venue = values.exchange.map({"Shanghai": "sh.", "Shenzhen": "sz."})
    ids = venue + code
    if not code.str.fullmatch(r"[0-9]{6}").all() or ids.hasnans or ids.duplicated().any():
        raise AdmissionError("Invalid or duplicate constituent identity in the workbook")
    px, cap, pct = (pd.to_numeric(values[key], errors="coerce") for key in FIELDS[-3:])
    if (not np.isfinite(np.r_[px, cap, pct]).all() or min(px.min(), cap.min(), pct.min()) <= 0
            or not np.allclose(100 * cap / cap.sum(), pct, atol=.00051, rtol=0)):
        raise AdmissionError("CSI weights fail the adjusted index capitalization cross-check")
    return pd.DataFrame({"instrument_id": ids, "weight_pct": pct,
                         "benchmark_weight": pct / pct.sum(), "reference_open": px}), generated


def read_deliveries(root, sessions, *, index_code="000852"):
    """Bind each native opening basket to its reviewed delivery record.

    The issuer's effective-dated next-opening workbook establishes both
    constituents and weights. A supplied independent list is cross-checked.
    """
    root = root.resolve()
    source = pd.read_csv(root / "deliveries.csv", dtype=str)
    keys = {"effective_date", "workbook", "workbook_sha256", "flag", "flag_sha256",
            "receipt", "receipt_sha256"}
    if (not keys.issubset(source) or source[list(keys)].isna().any(axis=None)
            or source.effective_date.duplicated().any()):
        raise AdmissionError("Expected one complete CSI next-opening delivery per effective date")
    results = {}
    for row in source.sort_values("effective_date").itertuples(index=False):
        day = row.effective_date
        workbook = checked_file(root, row.workbook, row.workbook_sha256)
        flag = checked_file(root, row.flag, row.flag_sha256)
        receipt = json.loads(checked_file(root, row.receipt, row.receipt_sha256).read_bytes())
        basket, generated = decode_opening_workbook(PurePosixPath(row.workbook).name, workbook.read_bytes(),
                                                    flag.read_bytes(), index_code, day, sessions)
        if (receipt.get("index_code") != index_code or receipt.get("effective_date") != day
                or receipt.get("workbook_sha256") != row.workbook_sha256
                or receipt.get("flag_sha256") != row.flag_sha256):
            raise AdmissionError(f"CSI delivery receipt is for different bytes or a different session on {day}")
        if not receipt.get("delivery_evidence") or not receipt.get("delivery_evidence_sha256"):
            raise AdmissionError(f"Missing original delivery evidence for {day}")
        evidence = checked_file(root, receipt["delivery_evidence"], receipt["delivery_evidence_sha256"])
        if evidence in {workbook, flag} or receipt["delivery_evidence_sha256"] in {
            row.workbook_sha256, row.flag_sha256,
        }:
            raise AdmissionError(f"Delivery evidence must establish receipt of the workbook on {day}")
        cutoff = utc(f"{day}T09:15:00+08:00")
        observed = utc(receipt.get("first_observed_at"))
        if not generated <= observed < cutoff:
            raise AdmissionError(f"CSI weights or membership were not available by the cutoff on {day}")
        membership_fields = {"membership", "membership_sha256", "membership_observed_at",
                             "membership_evidence", "membership_evidence_sha256"}
        if membership_fields.intersection(receipt):
            if not membership_fields.issubset(receipt):
                raise AdmissionError(f"Incomplete supplementary membership evidence for {day}")
            members_path = checked_file(root, receipt["membership"], receipt["membership_sha256"])
            checked_file(root, receipt["membership_evidence"], receipt["membership_evidence_sha256"])
            if utc(receipt["membership_observed_at"]) >= cutoff:
                raise AdmissionError(f"Supplementary membership was unavailable by the cutoff on {day}")
            members = pd.read_csv(members_path, dtype=str)
            if (set(members.columns) != {"index_code", "effective_date", "instrument_id"}
                    or not members.index_code.eq(index_code).all() or not members.effective_date.eq(day).all()
                    or not members.instrument_id.is_unique or set(members.instrument_id) != set(basket.instrument_id)):
                raise AdmissionError(f"Independent effective membership differs from the CSI workbook on {day}")
        results[day] = basket.assign(index_code=index_code, effective_date=day,
                                     native_workbook_sha256=row.workbook_sha256,
                                     delivery_receipt_sha256=row.receipt_sha256)
    return results
