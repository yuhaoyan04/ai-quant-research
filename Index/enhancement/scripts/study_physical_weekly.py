"""Replay admitted CSI 1000 weekly targets with raw shares and opening auction evidence."""

import argparse
from dataclasses import asdict
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd

from index_build.decision_ledger import weekly_input_proof
from index_build.governance import AdmissionError, require_archive_coverage, utc
from index_build.weekly_enhancement import WEEKLY
from index_paths import ENHANCEMENT


FIRST, LAST = "2020-01-01", "2024-12-31"
PENALTY_BP = 3.


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def admitted_inputs(args):
    calendar_path = ENHANCEMENT / "data/inception/20261125/calendar.csv"
    require_archive_coverage(args.readiness_ledger, WEEKLY.index_code, "2014-11-03", LAST, calendar_path=calendar_path)
    calendar, expected, proof = weekly_input_proof(calendar_path, args.readiness_ledger,
                                                    args.weekly_receipts, args.receipt_files, FIRST, LAST)
    receipts = pd.read_csv(args.weekly_receipts, dtype=str)
    for row in receipts[["execution_date", "cutoff"]].drop_duplicates().itertuples(index=False):
        if utc(row.cutoff) >= utc(f"{row.execution_date}T09:14:59+08:00"):
            raise AdmissionError(f"The cutoff must precede order commitment on {row.execution_date}")
    selection = json.loads((args.study / "selection.json").read_text())
    weights_file = args.study / "targets.parquet"
    if (selection.get("policy") != WEEKLY.manifest() or selection.get("holdout_accessed") is not False
            or selection.get("research_end") != LAST or set(selection["weekly_dates"]) != expected
            or selection.get("decision_proof") != proof or selection.get("targets_sha256") != digest(weights_file)):
        raise AdmissionError("The target archive does not match the frozen policy and admitted weekly receipts")
    return calendar, expected, weights_file


def read_bundle(root):
    manifest = json.loads((root / "manifest.json").read_text())
    names = ("marks", "preopen", "auction", "distributions", "rights")
    if (manifest.get("scope") != "admitted_2020_2024" or manifest.get("holdout_accessed") is not False
            or any(digest(root / f"{name}.parquet") != manifest["sha256"].get(name) for name in names)):
        raise AdmissionError("Expected a dated and immutable physical-input release")
    return {name: root / f"{name}.parquet" for name in names}, manifest


def rows_by_day(path):
    table = pd.read_parquet(path, filters=[("trade_date", ">=", FIRST), ("trade_date", "<=", LAST)])
    table["trade_date"] = pd.to_datetime(table.trade_date, format="%Y-%m-%d").dt.date
    return {day: rows.set_index("security_id", verify_integrity=True)
            for day, rows in table.groupby("trade_date", sort=True)}


def distribution_events(files):
    # Import the shared order and entitlement package only for admitted research.
    from quant_research.physical_entitlements import Distribution
    from quant_research.rights_subscriptions import RightsIssue

    result = []
    for name, cls in (("distributions", Distribution), ("rights", RightsIssue)):
        records = pd.read_parquet(files[name], filters=[("ex_date", ">=", FIRST), ("ex_date", "<=", LAST)]).to_dict("records")
        for row in records:
            known = utc(row.pop("known_at"))
            decision = row["payment_session"] if name == "rights" else row["ex_date"]
            if known >= utc(f"{decision}T09:14:59+08:00"):
                raise AdmissionError(f"Corporate-action terms were unavailable before {decision}")
            dates = [key for key in row if key.endswith("_date") or key in {"payment_session", "payment_deadline"}]
            for key in dates:
                row[key] = date.fromisoformat(row[key]) if pd.notna(row[key]) and row[key] else None
            if name == "rights":
                row["subscription_unit"] = int(row["subscription_unit"])
            result.append((name, cls(**row)))
    return [e for name, e in result if name == "distributions"], [e for name, e in result if name == "rights"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("readiness-ledger", "weekly-receipts", "receipt-files", "study", "physical-inputs", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    try:
        calendar, expected, weights_file = admitted_inputs(args)
        inputs, manifest = read_bundle(args.physical_inputs)
    except AdmissionError as error:
        parser.error(str(error))
    from index_build.physical_weekly import replay_physical

    if args.output.exists():
        parser.error("Write each run into a new directory")
    policy = WEEKLY
    weights = pd.read_parquet(weights_file, filters=[("trade_date", ">=", FIRST), ("trade_date", "<=", LAST),
                                                    ("strategy", "in", [policy.primary_strategy, policy.passive_control])])
    targets = {}
    for strategy in (policy.primary_strategy, policy.passive_control):
        grouped = weights.loc[weights.strategy.eq(strategy)].groupby("trade_date")
        if set(grouped.groups) != expected:
            raise AdmissionError(f"Incomplete scheduled targets for {strategy}")
        targets[strategy] = {date.fromisoformat(day): rows.set_index("security_id", verify_integrity=True).target_weight
                             for day, rows in grouped}
    calendar = calendar[calendar.get_loc(min(expected)) - 1:calendar.get_loc(LAST) + 1]
    sessions = [date.fromisoformat(day) for day in calendar]
    quotes = tuple(rows_by_day(inputs[key]) for key in ("marks", "preopen", "auction"))
    distributions, rights = distribution_events(inputs)
    arms = ((policy.passive_control, policy.passive_control, None),
            ("frozen_tilt", policy.primary_strategy, None), ("capacity_tilt", policy.primary_strategy, PENALTY_BP))
    results = {}
    for arm, strategy, penalty in arms:
        ledger, account, events = replay_physical(
            sessions, targets[strategy], *quotes, distributions, rights, capital_cny=1e9,
            passive=targets[policy.passive_control], penalty_bp=penalty,
        )
        results[arm] = (ledger, account, events)
    args.output.mkdir(parents=True)
    for arm, (ledger, account, events) in results.items():
        positions = [(row.trade_date, sid, shares) for row in ledger.itertuples() for sid, shares in row.positions.items()]
        pd.DataFrame(positions, columns=["trade_date", "security_id", "shares"]).to_parquet(
            args.output / f"{arm}_positions.parquet", index=False)
        ledger.drop(columns="positions").to_parquet(args.output / f"{arm}_daily.parquet", index=False)
        fills = []
        for fill in account.fills:
            fields = asdict(fill)
            fees = fields.pop("fees")
            fills.append({**fields, **fees, "total_fees": fill.fees.total})
        pd.DataFrame(fills).to_csv(args.output / f"{arm}_fills.csv", index=False)
        pd.DataFrame(asdict(e) for e in account.events).to_csv(args.output / f"{arm}_orders.csv", index=False)
        pd.DataFrame(events).to_csv(args.output / f"{arm}_entitlements.csv", index=False)
    returns = pd.DataFrame({arm: ledger.set_index("trade_date").net_return for arm, (ledger, _, _) in results.items()})
    from index_build.physical_weekly import paired_metrics

    execution = []
    for arm, (ledger, _, _) in results.items():
        intended = ledger.desired_cny.sum()
        sent = ledger.submitted_cny.sum()
        filled = ledger.filled_cny_at_reference.sum()
        prev_nav = ledger.nav.shift().fillna(1e9)
        execution.append({"strategy": arm,
                          "filled_over_presized_intent": filled / intended if intended else None,
                          "filled_over_submitted": filled / sent if sent else None,
                          "turnover_annual_one_way": 126 * (ledger.filled_cny_at_open / prev_nav).mean(),
                          "fees_cny": ledger.fees_cny.sum(), "slippage_cny": ledger.slippage_cny.sum()})
    metrics = paired_metrics(returns, policy.passive_control)
    metrics.merge(pd.DataFrame(execution), validate="one_to_one").to_csv(args.output / "metrics.csv", index=False)
    (args.output / "run.json").write_text(json.dumps({
        "initial_capital_cny": int(1e9), "physical_inputs": manifest, "targets_sha256": digest(weights_file),
        "target_penalty_bp": PENALTY_BP, "holdout_accessed": False,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
