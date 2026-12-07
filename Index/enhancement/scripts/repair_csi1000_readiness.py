"""Recheck CSI 1000 monthly price gaps against official effective-dated changes."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import pandas as pd

from audit_csi1000_recovery import instrument, read_book, read_changes
from check_historical_inputs import INCEPTION, file_hash, input_data, maintenance_scope
from index_build.csi1000_history import load_event_inputs
from index_build.csi_opening_delivery import read_deliveries
from index_build.governance import READINESS_FLAGS, audit_archive, read_archive
from index_build.readiness_evidence import apply_monthly_receipts, checked_file
from index_paths import REPLICATION, WORKSPACE


CODE = "000852"
SOURCE = WORKSPACE / "A-Share/data/processed/a_share_audited_research_v60"
TEMP = REPLICATION / "data/benchmark_v1/csi1000_temporary_events.csv"


@dataclass(frozen=True)
class Event:
    effective_date: str
    notice_id: str
    announced: str
    add: frozenset[str]
    remove: frozenset[str]


def selected_snapshots(weights):
    return {day: set(rows.instrument_id) for day, rows in weights.loc[weights.index_code.eq(CODE)].groupby("weight_as_of")}


def review_amendments(root, sessions):
    if root is None:
        return {}
    root = root.resolve()
    entries = json.loads((root / "amendments.json").read_bytes())["amendments"]
    result = {}
    for row in entries:
        notice = checked_file(root, row["notice_file"], row["notice_sha256"])
        appendix = checked_file(root, row["appendix_file"], row["appendix_sha256"])
        data = json.loads(notice.read_bytes())["data"]
        links = data["enclosureList"]
        text = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", data["content"]))
        close = row["effective_close_date"]
        year, month, day = map(int, close.split("-"))
        effective = row["effective_date"]
        if (str(data["id"]) != row["notice_id"] or data["publishDate"] != row["announcement_date"]
                or not row["announcement_date"] <= close or close not in sessions
                or sessions[sessions.get_loc(close) + 1] != effective
                or f"{year}年{month}月{day}日收市后" not in text
                or not any(link["fileUrl"] == row["appendix_url"] for link in links)
                or effective in result or row["index_code"] != CODE):
            raise ValueError(f"Conflicting official review amendment for {effective}")
        result[effective] = {**row, **read_changes(appendix)}
    return result


def event_inventory(directory, sessions, snapshots, amendment_archive=None):
    reviews, coverage, temporary = load_event_inputs(directory, TEMP)
    manifest = json.loads((directory / "source/regular-rebalances/manifest.json").read_bytes())["source_files"]
    evidence_dir = directory / "source/regular-rebalances"
    changes = pd.read_csv(directory / "replication/official_regular_review_changes.csv", dtype=str)
    changes = changes.loc[changes.index_code.eq(CODE)]
    events, diagnostics = [], []
    amended = review_amendments(amendment_archive, sessions)
    if set(amended) - set(coverage.index):
        raise ValueError("An amendment has no original regular-review event")
    for day, row in coverage.iterrows():
        ids = changes.loc[changes.effective_date.eq(day)]
        counts = {action: frozenset(ids.loc[ids.action.eq(action), "instrument_id"]) for action in ("add", "remove")}
        for filename in (f"{row.notice_id}.json", row.appendix_filename):
            if pd.notna(filename) and file_hash(evidence_dir / filename) != manifest[filename]["sha256"]:
                raise ValueError(f"Changed official evidence: {filename}")
        status = "announcement_without_csi1000_changes"
        notice_id, announced = row.notice_id, row.announcement_date
        if pd.notna(row.appendix_filename):
            notice = json.loads((evidence_dir / f"{row.notice_id}.json").read_bytes())["data"]
            if notice["publishDate"] != row.announcement_date or day not in sessions or not counts["remove"]:
                raise ValueError(f"Missing original effective-day evidence for {day}")
            if read_changes(evidence_dir / row.appendix_filename) != counts:
                raise ValueError(f"Stored constituent deltas disagree with the official appendix on {day}")
            if day in amended:
                update = amended[day]
                if update["prior_notice_id"] != row.notice_id or not row.announcement_date < update["announcement_date"]:
                    raise ValueError(f"Amendment does not supersede the original review on {day}")
                counts = {action: frozenset(update[action]) for action in ("add", "remove")}
                notice_id, announced = update["notice_id"], update["announcement_date"]
            # The 2019 event also changes a security's ticker on the same day.
            if day == "2019-12-16":
                filename = "2019-12-16-code-change.pdf"
                if file_hash(evidence_dir / filename) != manifest[filename]["sha256"]:
                    raise ValueError("Changed evidence for the 2019 security-code change")
                counts["add"] |= {"sz.001914"}
                counts["remove"] |= {"sz.000043"}
            before = snapshots[row.prior_snapshot_date]
            proposed = (before - counts["remove"]) | counts["add"]
            if (not counts["remove"] <= before or counts["add"] & (before - counts["remove"])
                    or len(proposed) != len(before) or (day in reviews and set(reviews[day]) != proposed)):
                raise ValueError(f"Official constituent reconstruction disagrees on {day}")
            matches = proposed == snapshots[row.post_effective_snapshot_date]
            status = ("replay_matches_next_close_snapshot" if matches
                      else "replayed_basket_conflicts_with_next_close_snapshot")
            if matches:
                events.append(Event(day, notice_id, announced, **counts))
        diagnostics.append({"effective_date": day, "notice_id": notice_id, "announcement_date": announced,
                            "prior_notice_id": row.notice_id if day in amended else None,
                            "kind": "regular", "membership_status": status,
                            "next_observed_close_date": row.post_effective_snapshot_date,
                            "next_open_weight_receipt_verified": False})
    for row in temporary.itertuples(index=False):
        path = TEMP.parent / "csi1000_events" / f"{row.notice_id}.xlsx"
        lists = {sheet: {instrument(item[2]) for item in rows if item[0] == CODE}
                 for sheet, rows in read_book(path)}
        if (lists["调入"] != {row.incoming} or lists["调出"] != {row.outgoing}
                or sessions[sessions.get_loc(row.notice_close_date) + 1] != row.effective_date):
            raise ValueError(f"Temporary changes differ from the issuer appendix: {row.notice_id}")
        events.append(Event(row.effective_date, row.notice_id, row.published_date,
                            frozenset({row.incoming}), frozenset({row.outgoing})))
        diagnostics.append({"effective_date": row.effective_date, "notice_id": row.notice_id,
                            "announcement_date": row.published_date, "kind": "temporary",
                            "membership_status": "official_changes_verified", "next_open_weight_receipt_verified": False})
    return sorted(events, key=lambda e: e.effective_date), pd.DataFrame(diagnostics).sort_values("effective_date")


def member_path(start, end, sessions, initial, events):
    members = set(initial)
    dates = {}
    changes = {e.effective_date: e for e in events if start < e.effective_date <= end}
    for day in sessions[(sessions >= start) & (sessions <= end)]:
        event = changes.get(day)
        if event:
            if (not event.announced < event.effective_date or not event.remove <= members
                    or event.add & (members - event.remove) or len(event.add) != len(event.remove)):
                raise ValueError(f"Unreconciled official change on {day}")
            members = (members - event.remove) | event.add
        dates[day] = members
    return dates, changes


def verify_window_prices(directory, source, days, weight_as_of):
    keys = ["trade_date", "instrument_id"]
    pairs = pd.DataFrame(((day, sid) for day, members in days.items() for sid in sorted(members)), columns=keys)
    old = pd.concat([
        pd.read_parquet(directory / f"readiness/prices_{year}.parquet", columns=[*keys, "price_audit_status"],
                        filters=[("index_code", "=", CODE), ("weight_as_of", "=", weight_as_of)])
        for year in sorted({day[:4] for day in days})
    ])
    existing = pairs.merge(old, on=keys, how="left", validate="one_to_one")
    sufficient = existing.price_audit_status.isin(
        ["verified_proportional_price", "reported_no_trade", "documented_suspension", "legacy_proportional_link_verified"])
    pending = existing.loc[~sufficient, keys].copy()
    pending["trade_date"] = pd.to_datetime(pending.trade_date)
    if pending.empty:
        return pending, 0
    q = pd.read_parquet(source, columns=[*keys, "qfq_status", "qfq_return_1d", "open", "close", "trade_status"],
                        filters=[("canonical_security_day", "=", True), ("trade_date", "in", pending.trade_date.unique().tolist()),
                                 ("instrument_id", "in", pending.instrument_id.unique().tolist())])
    marks = pending.merge(q, on=keys, how="left", validate="one_to_one")
    good = (marks.qfq_status.eq("linked") & marks.qfq_return_1d.notna() & marks.open.gt(0) & marks.close.gt(0))
    good |= marks.qfq_status.eq("no_trade") & marks.trade_status.eq(0)
    return marks.loc[~good], int(good.sum())


def audit_native_windows(ledger, native, events, close_snapshots, sessions, last_session, directory, daily):
    result = ledger.copy()
    result["weight_basis"] = "archived_close"
    month_rows = result.loc[result.index_code.eq(CODE)].sort_values("execution_date")
    following = month_rows.shift(-1)
    official_events = set(events.effective_date)
    by_day = {day: set(frame.instrument_id) for day, frame in native.items()}
    checks = []
    for row in month_rows.loc[month_rows.execution_date.isin(native)].itertuples():
        start = row.execution_date
        following_row = following.loc[row.Index]
        if pd.notna(following_row.execution_date):
            available = sessions[(sessions >= start) & (sessions < following_row.execution_date)]
            closed = following_row.signal_date
        else:
            available = sessions[(sessions >= start) & (sessions <= last_session)]
            observed = [day for day in close_snapshots if start <= day <= last_session]
            closed = max(observed, default=None)
        needed = sorted(official_events.intersection(available) - by_day.keys())
        result.loc[row.Index, ["weight_basis", *list(READINESS_FLAGS)[:3]]] = [
            "issuer_next_open", True, True, True,
        ]
        members, preceding = None, None
        days, missing_transition_dates = {}, []
        for day in available:
            updated = by_day.get(day, members)
            if (members is not None and updated != members and day not in official_events
                    and preceding not in by_day):
                missing_transition_dates.append(day)
            members, preceding = updated, day
            days[day] = members
        matched_close = closed in days and closed in close_snapshots and days[closed] == close_snapshots[closed]
        pending = None
        if not needed and not missing_transition_dates and matched_close:
            unresolved, _ = verify_window_prices(directory, daily, days, row.signal_date)
            pending = len(unresolved)
        result.at[row.Index, "price_checks_passed"] = pending == 0
        result.at[row.Index, "unresolved_price_rows"] = pending if pending is not None else pd.NA
        checks.append({"execution_date": start, "missing_change_deliveries": needed,
                       "missing_transition_dates": missing_transition_dates,
                       "matches_next_closed_basket": matched_close, "unresolved_price_rows": pending})
    return result, checks


def repair(directory, source_release, archive_receipts, output, official_deliveries=None, amendment_archive=None):
    daily = source_release.with_name("history.parquet")
    version = json.loads(source_release.read_bytes())
    daily_sha = file_hash(daily)
    if (version["acceptance"]["research_dataset_passed"] is not True
            or version["acceptance"]["holdout_accessed"] is not False
            or daily_sha != version["files"][f'{version["dataset"]}/history.parquet']):
        raise ValueError("Reference history does not match its audited release")
    index, schedule, weights, sessions = input_data(directory)
    index, schedule = maintenance_scope(index, schedule)
    sessions = pd.Index(sessions)
    original = directory / "readiness/readiness_calendar.csv"
    ledger = read_archive(original.read_bytes())
    if not set(ledger.loc[ledger.index_code.eq(CODE), "execution_date"]) == set(
        schedule.loc[schedule.index_code.eq(CODE), "execution_date"]
    ):
        raise ValueError("Selected weights and original readiness have different calendars")
    ledger["ready"] = ledger[list(READINESS_FLAGS)].all(axis=1)
    snapshots = selected_snapshots(weights)
    events, public = event_inventory(directory, sessions, snapshots, amendment_archive)
    segment = ledger.loc[ledger.index_code.eq(CODE)].sort_values("execution_date")
    next_rows = segment.shift(-1)
    repaired, remaining = [], []
    for row in segment.loc[segment.complete_weight_snapshot & ~segment.price_checks_passed].itertuples():
        next_row = next_rows.loc[row.Index]
        if pd.isna(next_row.execution_date) or next_row.signal_date not in snapshots:
            continue
        # Keep the prior audit's inclusive end and independently compare the event replay at the next close.
        days, used = member_path(row.signal_date, next_row.execution_date, sessions, snapshots[row.signal_date], events)
        if not used or days[next_row.signal_date] != snapshots[next_row.signal_date]:
            continue
        unresolved, new_marks = verify_window_prices(directory, daily, days, row.signal_date)
        remaining.extend(unresolved.assign(weight_as_of=row.signal_date).to_dict("records"))
        ledger.at[row.Index, "unresolved_price_rows"] = len(unresolved)
        ledger.at[row.Index, "price_checks_passed"] = unresolved.empty
        repaired.append({"signal_date": row.signal_date, "old_unresolved_rows": int(row.unresolved_price_rows),
                         "new_unresolved_rows": len(unresolved), "new_name_date_marks_verified": new_marks,
                         "next_snapshot_membership_overlap": len(days[next_row.signal_date]),
                         "notice_ids": [e.notice_id for e in used.values()]})
    original_counts = audit_archive(original)["indices"]
    if archive_receipts is not None:
        ledger = apply_monthly_receipts(ledger, weights, archive_receipts)
    native = read_deliveries(official_deliveries, sessions) if official_deliveries is not None else {}
    if official_deliveries is not None and not native:
        raise ValueError("The supplied native delivery directory contains no approved files")
    if native:
        last_session = index.loc[index.index_code.eq(CODE), "trade_date"].max()
        ledger, native_checks = audit_native_windows(ledger, native, public, snapshots, sessions, last_session,
                                                     directory, daily)
    else:
        native_checks = []
    ledger["ready"] = ledger[list(READINESS_FLAGS)].all(axis=1)
    output.mkdir(parents=True)
    if native:
        filename = output / "verified_native_opening_weights.parquet"
        pd.concat(native.values(), ignore_index=True).to_parquet(filename, index=False)
        ledger["native_opening_weights_sha256"] = file_hash(filename)
    ledger.to_csv(output / "readiness_calendar.csv", index=False)
    public.to_csv(output / "official_membership_events.csv", index=False)
    unresolved_periods = ledger.loc[ledger.index_code.eq(CODE) & ~ledger.ready].copy()
    unresolved_periods = unresolved_periods[["signal_date", "execution_date", "source", *READINESS_FLAGS]]
    unresolved_periods.to_csv(output / "monthly_receipt_gaps.csv", index=False)
    if remaining:
        pd.DataFrame(remaining).to_csv(output / "unresolved_rechecked_prices.csv", index=False)
    after = audit_archive(output / "readiness_calendar.csv")["indices"]
    result = {"old_readiness_sha256": file_hash(original), "audited_history_sha256": daily_sha,
              "before": original_counts, "after": after, "valuation_rechecks": repaired,
              "official_event_membership": public.membership_status.value_counts().to_dict(),
              "native_valuation_checks": native_checks,
              "review_amendments_sha256": file_hash(amendment_archive / "amendments.json") if amendment_archive else None,
              "weekly_strategy_has_been_replayed": False}
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inception", type=Path, default=INCEPTION)
    parser.add_argument("--release", type=Path, default=SOURCE / "release.json")
    parser.add_argument("--monthly-receipts", type=Path)
    parser.add_argument("--official-deliveries", type=Path, help="Original 000852 next-opening workbooks and receipts")
    parser.add_argument("--review-amendments", type=Path, help="Hashed official corrections to a previously announced review")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(repair(args.inception, args.release, args.monthly_receipts, args.output,
                            args.official_deliveries, args.review_amendments), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
