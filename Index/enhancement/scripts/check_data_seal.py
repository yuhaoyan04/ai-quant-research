"""Check data sealing prerequisites without reading strategy outcome series."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd

from index_build.decision_ledger import weekly_input_proof
from index_build.governance import AdmissionError, audit_archive, require_archive_coverage
from index_build.weekly_enhancement import rebalance_dates
from index_paths import ENHANCEMENT


FIRST, LAST = "2020-01-01", "2024-12-31"


def check(readiness, calendar, auctions, receipts, receipt_files):
    archive = audit_archive(readiness)
    stock = next(row for row in archive["indices"] if row["code"] == "000852")
    gates = []
    try:
        require_archive_coverage(readiness, "000852", "2014-11-03", LAST, calendar_path=calendar)
        error = None
    except AdmissionError as exc:
        error = str(exc)
    gates.append({"check": "historical_baskets", "passed": error is None, "detail": error,
                  "all_archive_periods": stock["scheduled"], "all_admitted_periods": stock["eligible"]})
    try:
        _, _, proof = weekly_input_proof(calendar, readiness, receipts, receipt_files, FIRST, LAST)
        error = None
    except AdmissionError as exc:
        error, proof = str(exc), None
    gates.append({"check": "weekly_input_receipts", "passed": error is None, "detail": error, "proof": proof})
    sessions = pd.Index(pd.read_csv(calendar, dtype=str).trade_date)
    scoped = sessions[(sessions >= FIRST) & (sessions <= LAST)]
    expected = rebalance_dates(sessions, scoped[0], scoped[-1])
    volume = json.loads(auctions.read_bytes())
    dates = [row["trade_date"] for row in volume["auction_days"]]
    if volume.get("holdout_accessed") is not False or len(dates) != len(set(dates)):
        raise ValueError("Auction inventory has conflicting dates or an unsupported research scope")
    absent = sorted(expected - set(dates))
    gates.append({"check": "opening_auction_dates", "passed": not absent, "required_dates": len(expected),
                  "observed_dates": len(expected & set(dates)), "missing_dates": absent,
                  "detail": "Date coverage is a necessary condition. A complete run must also reconcile per-security price and quantity."})
    return {"index_code": "000852", "research_first": FIRST, "research_last": LAST,
            "status": "inputs_ready_for_full_validation" if all(gate["passed"] for gate in gates) else "blocked",
            "data_sealed": False, "checks": gates,
            "remaining_full_validation": ["per_order_auction_coverage", "raw_share_entitlement_coverage",
                                           "frozen_targets_and_risk_binding"],
            "strategy_outcomes_read": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, default=ENHANCEMENT / "analysis/csi1000-readiness-repair-v2/readiness_calendar.csv")
    parser.add_argument("--calendar", type=Path, default=ENHANCEMENT / "data/inception/20261125/calendar.csv")
    parser.add_argument("--auctions", type=Path, default=ENHANCEMENT / "analysis/csi1000-data-recovery-v2/snapshot/auction_coverage.json")
    parser.add_argument("--weekly-receipts", type=Path)
    parser.add_argument("--receipt-files", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Each preflight must use a new output directory")
    result = check(args.readiness, args.calendar, args.auctions, args.weekly_receipts, args.receipt_files)
    inputs = {"readiness": args.readiness, "calendar": args.calendar, "auctions": args.auctions,
              "implementation": Path(__file__)}
    if args.weekly_receipts is not None and args.weekly_receipts.is_file():
        inputs["weekly_receipts"] = args.weekly_receipts
    hashes = {}
    for name, path in inputs.items():
        with path.open("rb") as file:
            hashes[name] = file_digest(file, "sha256").hexdigest()
    result["input_sha256"] = hashes
    args.output.mkdir(parents=True)
    with (args.output / "preflight.json").open("x") as file:
        file.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "data_sealed", "strategy_outcomes_read")}, indent=2))
    raise SystemExit(0 if result["status"] == "inputs_ready_for_full_validation" else 2)


if __name__ == "__main__":
    main()
