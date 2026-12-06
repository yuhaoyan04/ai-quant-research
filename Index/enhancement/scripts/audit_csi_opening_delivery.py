"""Build a dated CSI delivery checklist and validate native supplier exports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from index_build.csi_opening_delivery import decode_opening_workbook, read_deliveries
from index_build.weekly_enhancement import rebalance_dates
from index_paths import INDEX


PUBLIC = INDEX / "enhancement/analysis/csi1000-readiness-repair-v1"


def required_dates(ledger, events, sessions):
    months = set(ledger.loc[ledger.index_code.eq("000852") & ~ledger.ready, "execution_date"])
    notices = events.set_index("effective_date", verify_integrity=True)
    research = sessions[(sessions >= "2020-01-01") & (sessions <= "2024-12-31")]
    weeks = rebalance_dates(sessions, research[0], research[-1])
    dates = sorted(months | set(notices.index) | weeks)
    if not set(dates).issubset(sessions) or sessions.get_loc(dates[0]) == 0:
        raise ValueError("The exchange calendar is incomplete for the procurement dates")
    return pd.DataFrame([{"index_code": "000852", "effective_date": day,
                          "preceding_session": sessions[sessions.get_loc(day) - 1],
                          "source_data_cutoff_cst": f"{day}T09:15:00+08:00",
                          "monthly_archive": day in months, "official_change": day in notices.index,
                          "notice_id": notices.at[day, "notice_id"] if day in notices.index else "",
                          "weekly_order": day in weeks} for day in dates])


def public_sample(file, sessions):
    name = "000300weightnextday20260723.xls"
    with ZipFile(file) as archive:
        workbook, flag = archive.read(name), archive.read(name.replace(".xls", ".flg"))
    weights, generated = decode_opening_workbook(name, workbook, flag, "000300", "2026-07-24", sessions)
    return {"index_code": "000300", "effective_date": "2026-07-24", "rows": len(weights),
            "flag_generation_at": generated.isoformat(), "weight_sum_pct": float(weights.weight_pct.sum()),
            "workbook_sha256": sha256(workbook).hexdigest(), "flag_sha256": sha256(flag).hexdigest(),
            "delivery_time_verified": False, "applicable_to_csi1000": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readiness", type=Path, default=PUBLIC / "readiness_calendar.csv")
    p.add_argument("--events", type=Path, default=PUBLIC / "official_membership_events.csv")
    p.add_argument("--calendar", required=True, type=Path)
    p.add_argument("--official-deliveries", type=Path)
    p.add_argument("--public-sample", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    ledger = pd.read_csv(a.readiness, dtype={"index_code": str})
    sessions = pd.Index(pd.read_csv(a.calendar, dtype=str).trade_date)
    if sessions.empty or not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Expected a complete, ordered exchange calendar")
    checklist = required_dates(ledger, pd.read_csv(a.events, dtype=str), sessions)
    native = read_deliveries(a.official_deliveries, sessions) if a.official_deliveries else {}
    checklist["native_delivery_and_membership_verified"] = checklist.effective_date.isin(native)
    result = {col: int(checklist[col].sum()) for col in ("monthly_archive", "official_change", "weekly_order",
                                                       "native_delivery_and_membership_verified")}
    result["distinct_requested_dates"] = len(checklist)
    result["monthly_archive_matched"] = int((checklist.monthly_archive & checklist.native_delivery_and_membership_verified).sum())
    if a.public_sample:
        result["official_format_example"] = public_sample(a.public_sample, sessions)
    a.output.mkdir(parents=True)
    checklist.to_csv(a.output / "requested_deliveries.csv", index=False)
    if native:
        pd.concat(native.values(), ignore_index=True).to_parquet(a.output / "verified_native_opening_weights.parquet", index=False)
    (a.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
