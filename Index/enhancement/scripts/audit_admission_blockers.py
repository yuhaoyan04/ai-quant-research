"""Explain the unmet archive conditions using the published readiness rows."""

import argparse
import json
from pathlib import Path

import pandas as pd

from index_build.governance import READINESS_FLAGS, read_archive


def blockers(path):
    archive = read_archive(path.read_bytes())
    rows = archive.loc[archive.index_code.eq("000852")].copy()
    if rows.empty:
        raise ValueError("The archive contains no CSI 1000 periods")
    states = {
        "complete_weight_snapshot": "missing_complete_weight_file",
        "weight_publication_before_execution_verified": "missing_pre_order_availability_evidence",
        "execution_membership_verified": "missing_effective_opening_membership_evidence",
        "price_checks_passed": "unresolved_valuation",
    }
    reasons = {key: rows.loc[~rows[key], "execution_date"].tolist() for key in READINESS_FLAGS}
    rows["unmet_conditions"] = rows.apply(
        lambda row: "|".join(states[key] for key in READINESS_FLAGS if not row[key]), axis=1)
    rows["admission_passed"] = rows[list(READINESS_FLAGS)].all(axis=1)
    summary = {"index_code": "000852", "periods": len(rows), "admitted": int(rows.admission_passed.sum()),
               "archive_type": "month_end_research_anchors_not_official_review_events",
               "complete_reconstruction_inputs": int((rows.complete_weight_snapshot & rows.price_checks_passed).sum()),
               "formal_admission_requires": list(READINESS_FLAGS),
               "auction_coverage_is_part_of_this_counter": False,
               "passed_by_condition": {label: int(rows[key].sum()) for key, label in READINESS_FLAGS.items()},
               "unmet_by_condition": {label: len(reasons[key]) for key, label in READINESS_FLAGS.items()},
               "historical_returns_replayed": False}
    return rows[["index_code", "signal_date", "execution_date", "source", "source_path",
                 "admission_passed", "unmet_conditions"]], summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = blockers(args.readiness)
    args.output.mkdir(parents=True)
    rows.to_csv(args.output / "period_blockers.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
