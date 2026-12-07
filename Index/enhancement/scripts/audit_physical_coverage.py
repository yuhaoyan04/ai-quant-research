"""Summarize validated auction extracts and index archive gaps without strategy outcomes."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from index_build.governance import audit_archive
from index_build.weekly_enhancement import rebalance_dates


def collect(auction_dirs, calendar_path, readiness_ledger, entitlement_inventory):
    audits = []
    quote_digests = set()
    for root in auction_dirs:
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["holdout_accessed"] is not False:
            raise ValueError("This audit expects only research data")
        quote_digests.add(manifest["daily_sha256"])
        path = root / "opening_auction.parquet"
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != manifest["matches_sha256"]:
            raise ValueError(f"Changed auction extract under {root}")
        matches = pd.read_parquet(BytesIO(payload), columns=["trade_date", "auction_price", "auction_volume_shares"])
        matches["cap"] = .05 * matches.auction_price * matches.auction_volume_shares
        for date, group in matches.groupby("trade_date"):
            details = next(d for d in manifest["days"] if d["trade_date"] == date)
            if len(group) != details["verified_opening_matches"]:
                raise ValueError(f"Auction report and source rows disagree on {date}")
            audits.append({**details, "archive_revision": manifest["revision"], "extract_sha256": manifest["matches_sha256"],
                           "median_cap_cny_at_5pct": float(group.cap.median()),
                           "p90_cap_cny_at_5pct": float(group.cap.quantile(.9)),
                           "names_with_cap_at_least_1m": int(group.cap.ge(1e6).sum())})
    if not audits or len({row["trade_date"] for row in audits}) != len(audits):
        raise ValueError("Need at least one unique auction extract per observed session")
    if len(quote_digests) != 1:
        raise ValueError("Auction extracts use different daily cross-check releases")
    dates = pd.Index(pd.read_csv(calendar_path, dtype=str).trade_date)
    research = dates[(dates >= "2020-01-01") & (dates <= "2024-12-31")]
    weekly = rebalance_dates(dates, research[0], research[-1])
    if any(row["trade_date"] not in research for row in audits):
        raise ValueError("Auction extracts must be on known research sessions")
    for row in audits:
        row["first_exchange_session_of_week"] = row["trade_date"] in weekly
    entitlement = json.loads(entitlement_inventory.read_text())
    if entitlement["holdout_outcomes_accessed"] is not False:
        raise ValueError("Expected a research-only entitlement inventory")
    return {"study_sessions": len(research), "weekly_openings": len(weekly),
            "observed_auction_sessions": len(audits), "observed_weekly_openings": sum(
                row["first_exchange_session_of_week"] for row in audits),
            "stock_day_auction_matches": sum(row["verified_opening_matches"] for row in audits),
            "daily_cross_check_sha256": quote_digests.pop(),
            "auction_days": sorted(audits, key=lambda x: x["trade_date"]),
            "archive": audit_archive(readiness_ledger),
            "entitlement_inventory_2020_2024": entitlement["recent_status"],
            "holdout_accessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auction-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--calendar", required=True, type=Path)
    parser.add_argument("--readiness-ledger", required=True, type=Path)
    parser.add_argument("--entitlement-inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = collect(args.auction_dirs, args.calendar, args.readiness_ledger, args.entitlement_inventory)
    with args.output.open("x") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
