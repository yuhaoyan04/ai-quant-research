"""Inspect only archived score-date metadata for the 2022–2024 weekly schedule."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from index_build.weekly_enhancement import rebalance_dates
from index_paths import ENHANCEMENT, WORKSPACE


FIRST, LAST = "2022-01-01", "2024-12-31"
CALENDAR = ENHANCEMENT / "data/inception/20261125/calendar.csv"
SCORES = WORKSPACE / "A-Share/data/processed/a_share_framework_transfer_scores_repaired_v24/fitted/scores.parquet"


def expected_signals(calendar):
    scoped = calendar[(calendar >= FIRST) & (calendar <= LAST)]
    dates = sorted(rebalance_dates(calendar, scoped[0], scoped[-1]))
    orders = []
    for day in dates:
        position = calendar.get_loc(day)
        if position < 2:
            raise ValueError("The audit needs two preceding exchange sessions")
        orders.extend((day, lag, calendar[position - lag]) for lag in (1, 2))
    return pd.DataFrame(orders, columns=["execution_date", "lag_sessions", "signal_date"])


def audit(receipts, expected):
    # Holiday-shortened weeks can reuse a signal date at different lags.
    counts = receipts.groupby(["trade_date", "available_date"], dropna=False).size().rename("count").reset_index()
    data = expected.merge(counts, left_on="signal_date", right_on="trade_date", how="left", validate="many_to_many")
    received = pd.to_datetime(data.available_date, format="%Y-%m-%d", errors="coerce")
    order = pd.to_datetime(data.execution_date)
    count = data["count"].fillna(0).astype(int)
    values = data.assign(recorded=count, before=count.where(received.lt(order), 0),
                         same_day=count.where(received.eq(order), 0), later=count.where(received.gt(order), 0))
    columns = ["execution_date", "lag_sessions", "signal_date"]
    return values.groupby(columns, as_index=False).agg(recorded=("recorded", "sum"), before=("before", "sum"),
                                                      same_day=("same_day", "sum"), later=("later", "sum"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calendar_payload = CALENDAR.read_bytes()
    calendar = pd.Index(pd.read_csv(BytesIO(calendar_payload), dtype=str).trade_date)
    expected = expected_signals(calendar)
    dates = [pd.Timestamp(day).date() for day in expected.signal_date.unique()]
    with SCORES.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
        file.seek(0)
        receipt = pd.read_parquet(file, columns=["trade_date", "available_date"], filters=[("trade_date", "in", dates)])
    receipt = receipt.assign(trade_date=receipt.trade_date.astype(str))
    details = audit(receipt, expected)
    out = {"scope": "score_dates_only_market_wide", "first": details.execution_date.min(),
           "last": details.execution_date.max(), "calendar_sha256": sha256(calendar_payload).hexdigest(),
           "scores_sha256": digest, "lags": []}
    for lag, rows in details.groupby("lag_sessions"):
        out["lags"].append({"lag_sessions": int(lag), "weeks": len(rows),
                            "weeks_with_prior_receipt": int(rows.before.gt(0).sum()),
                            "weeks_with_all_rows_prior": int((rows.before.eq(rows.recorded) & rows.recorded.gt(0)).sum()),
                            **{col: int(rows[col].sum()) for col in ("recorded", "before", "same_day", "later")}})
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    details.to_csv(args.output / "weekly_timing.csv", index=False)


if __name__ == "__main__":
    main()
