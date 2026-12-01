"""Audit observed close-weight snapshots at known official rebalance dates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from check_historical_inputs import INCEPTION, file_hash, input_data, maintenance_scope


def audit(directory: Path = INCEPTION) -> dict:
    index, schedule, weights, sessions = input_data(directory)
    index, _ = maintenance_scope(index, schedule)
    starts = index.groupby("index_code")["trade_date"].first().to_dict()
    end = index["trade_date"].max()
    source = directory / "source" / "rebalance-event-audit"
    provenance = json.loads((source / "manifest.json").read_bytes())
    for filename, expected in provenance["files"].items():
        if file_hash(source / filename) != expected:
            raise ValueError(f"The archived rebalance evidence changed: {filename}")
    events = pd.read_csv(source / "known_events.csv", dtype=str)
    keys = ["index_code", "effective_date"]
    if events.duplicated(keys).any() or not events["effective_date"].isin(sessions).all():
        raise ValueError("Each rebalance needs one valid effective trading date")
    for files in events["notice_file"]:
        if any(filename not in provenance["notices"] for filename in files.split("|")):
            raise ValueError("A known rebalance is missing its announcement archive")
    events = events.loc[events["effective_date"].ge(events["index_code"].map(starts))
                        & events["effective_date"].le(end)].copy()
    snapshots = {
        code: {day: rows for day, rows in frame.groupby("weight_as_of")}
        for code, frame in weights.groupby("index_code")
    }
    rows = []
    for event in events.itertuples(index=False):
        archive = snapshots[event.index_code]
        dates = sorted(archive)
        available = archive.get(event.effective_date)
        previous = [day for day in dates if day < event.effective_date]
        following = [day for day in dates if day > event.effective_date]
        rows.append({
            **event._asdict(),
            "effective_date_close_snapshot_observed": available is not None,
            "observed_constituents": 0 if available is None else len(available),
            "weight_sum_pct": None if available is None else float(available["weight_pct"].sum()),
            "weight_source": None if available is None else available["source"].iloc[0],
            "last_snapshot_before_event": previous[-1] if previous else None,
            "first_snapshot_after_event": following[0] if following else None,
        })
    coverage = pd.DataFrame(rows).sort_values(keys)
    destination = directory / "replication"
    coverage.to_csv(destination / "official_rebalance_event_coverage.csv", index=False)
    missing = coverage.loc[~coverage["effective_date_close_snapshot_observed"]]
    missing.to_csv(destination / "missing_official_rebalance_weights.csv", index=False)
    result = {
        "maintenance_start": starts,
        "cutoff": end,
        "event_inventory_scope": provenance["scope"],
        "inventory_complete_for_all_temporary_events": False,
        "all_rebalance_inputs_verified": False,
        "snapshot_test": "Exact effective-day complete closing-weight observations. Opening-weight inputs, if obtained, require their own date and corporate-action validation.",
        "by_index": {},
    }
    for code, block in coverage.groupby("index_code"):
        regular = block.loc[block["event_kind"].eq("regular")]
        result["by_index"][code] = {
            "known_effective_dates": len(block),
            "effective_dates_with_close_weights": int(block["effective_date_close_snapshot_observed"].sum()),
            "effective_dates_missing_close_weights": int((~block["effective_date_close_snapshot_observed"]).sum()),
            "regular_effective_dates": len(regular),
            "regular_dates_with_close_weights": int(regular["effective_date_close_snapshot_observed"].sum()),
        }
    (destination / "official_rebalance_event_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
