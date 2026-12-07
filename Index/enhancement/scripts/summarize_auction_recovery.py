"""Snapshot verified auction recovery artifacts without reading strategy returns."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

from audit_physical_coverage import collect
from check_data_seal import check
from index_build.archive_download import write_json
from index_paths import ENHANCEMENT, WORKSPACE


def summarize(recovery, existing, calendar, readiness, entitlements, output):
    if output.exists():
        raise ValueError("A recovery snapshot needs a new output directory")
    extracts = sorted({path.parent for path in (recovery / "extracts").glob("*/manifest.json")})
    coverage = collect([*existing, *extracts], calendar, readiness, entitlements)
    output.mkdir(parents=True)
    coverage_file = output / "auction_coverage.json"
    write_json(coverage_file, coverage)
    preflight = check(readiness, calendar, coverage_file, None, None)
    inputs = {"readiness": readiness, "calendar": calendar, "auction_coverage": coverage_file,
              "implementation": Path(__file__)}
    preflight["input_sha256"] = {}
    for name, path in inputs.items():
        with path.open("rb") as file:
            preflight["input_sha256"][name] = file_digest(file, "sha256").hexdigest()
    preflight["snapshot_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "preflight.json", preflight)
    return coverage, preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--existing", type=Path, nargs="+", required=True)
    parser.add_argument("--calendar", type=Path, default=ENHANCEMENT / "data/inception/20261125/calendar.csv")
    parser.add_argument("--readiness", type=Path, default=ENHANCEMENT / "analysis/csi1000-readiness-repair-v2/readiness_calendar.csv")
    parser.add_argument("--entitlements", type=Path, default=WORKSPACE / "A-Share/data/processed/a_share_entitlements_v60/entitlement_inventory.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coverage, preflight = summarize(args.recovery, args.existing, args.calendar, args.readiness,
                                    args.entitlements, args.output)
    print({"weekly_dates": coverage["observed_weekly_openings"], "status": preflight["status"],
           "data_sealed": preflight["data_sealed"]})
    raise SystemExit(2 if preflight["status"] == "blocked" else 0)


if __name__ == "__main__":
    main()
