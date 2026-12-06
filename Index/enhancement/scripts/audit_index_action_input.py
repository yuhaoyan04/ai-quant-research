"""Compare the frozen Index marks with the A-Share dated action audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare(legacy_root, audited_root, first, last):
    actions = pd.read_csv(audited_root / "action_audit.csv", parse_dates=["trade_date"])
    actions = actions.loc[actions.trade_date.dt.year.between(first, last)]
    results = []
    for year in range(first, last + 1):
        year_actions = actions.loc[actions.trade_date.dt.year.eq(year)]
        marks = pd.read_parquet(
            legacy_root / f"daily/year={year}/data.parquet",
            columns=["security_id", "trade_date", "qfq_status", "pre_close", "open", "close", "qfq_return_1d"],
            filters=[("canonical_security_day", "=", True)],
        )
        marks["trade_date"] = pd.to_datetime(marks.trade_date)
        paired = year_actions.merge(marks, how="left", on=["security_id", "trade_date"],
                                    suffixes=("_audit", "_legacy"), validate="one_to_one")
        accepted = paired.adjustment_accepted & paired.reference_ratio.ne(1) & paired.reference_ratio.notna()
        linked = paired.qfq_status_legacy.eq("linked")
        same_ref = np.isclose(paired.pre_close_audit, paired.pre_close_legacy, atol=.005, rtol=0)
        unknown = paired.action_evidence.eq("unconfirmed_break")
        observed = marks.loc[marks.qfq_status.eq("linked")]
        observed = observed.loc[observed.open.gt(0) & observed.close.gt(0) & observed.pre_close.gt(0)]
        gap = observed.open / observed.pre_close - 1
        error = (observed.qfq_return_1d - (observed.close / observed.pre_close - 1)).abs()
        results.append({
            "year": year,
            "legacy_canonical_rows": len(marks),
            "legacy_positive_linked_marks": len(observed),
            "legacy_open_gaps_over_2pct": int(gap.abs().gt(.02).sum()),
            "legacy_return_vs_close_over_reference_max_abs_error": float(error.max()),
            "audited_nonidentity_connections": int(accepted.sum()),
            "accepted_with_legacy_link_and_same_reference": int((accepted & linked & same_ref).sum()),
            "accepted_with_legacy_link_different_reference": int((accepted & linked & ~same_ref).sum()),
            "accepted_without_legacy_link": int((accepted & ~linked).sum()),
            "audited_unknown_connections": int(unknown.sum()),
            "audited_unknown_still_linked_in_legacy": int((unknown & linked).sum()),
        })
    return {"scope": "All canonical A-share rows in the legacy source; not an index membership or return test",
            "legacy": legacy_root.name, "audited": audited_root.name, "years": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--audited", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.legacy, args.audited, 2020, 2024)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
