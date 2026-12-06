"""Audit paired five-session endpoint definitions on fixed 2024 price inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd

from index_build.opening_research import five_session_labels


def audit(history, calendar):
    sessions = pd.read_csv(calendar, parse_dates=["trade_date"]).trade_date
    sessions = sessions.loc[sessions.dt.year.eq(2024)]
    quotes = pd.read_parquet(
        history,
        columns=["security_id", "trade_date", "open", "close", "pre_close", "observed_trade", "qfq_status"],
        filters=[("trade_date", ">=", pd.Timestamp("2024-01-01")),
                 ("trade_date", "<", pd.Timestamp("2025-01-01")), ("canonical_security_day", "=", True)],
    )
    computed = five_session_labels(quotes, sessions)
    eligible = computed.loc[computed.label_known_date.notna()]
    pair = eligible.dropna(subset=["close5d", "open5d"])
    gap = (pair.close5d - pair.open5d).abs()
    return {"scope": "2024 all-market canonical rows; matured within 2024; price endpoints only",
            "candidate_security_days": len(eligible), "paired_label_rows": len(pair),
            "median_abs_label_difference_bp": float(gap.median() * 1e4),
            "p90_abs_label_difference_bp": float(gap.quantile(.90) * 1e4),
            "pooled_pearson_correlation": float(pair.close5d.corr(pair.open5d))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.history, args.calendar)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
