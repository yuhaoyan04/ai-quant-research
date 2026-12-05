"""Verify a complete planned matrix, never promote it to final performance.

Individual ledger audits reconcile accounting. This gate additionally proves
that their saved receipts cover the exact plan, with no failures omitted and
no mixed engine, numerical snapshot or auditor versions.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import digest, verify_cached_bundle
from fit_rich_factor_study import write_json

PASSED = "ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE"


def terminal_stock_marks(frame, cutoffs, quantity):
    """Known financial closures zero stock value, never the cash claim."""
    if frame.empty:
        return 0
    cutoff = frame.security_id.map(cutoffs)
    selected = frame.loc[
        cutoff.notna()
        & pd.to_datetime(frame.trade_date).ge(cutoff)
        & frame[quantity].gt(0)
    ]
    if not selected.mark.eq(0).all():
        raise ValueError("A known closed long stock or stock claim retains a price")
    return len(selected)


def complete_journal(journal, plan):
    expected = {s["id"]: s for s in plan["specs"]}
    if len(expected) != len(plan["specs"]):
        raise ValueError("Duplicate planned account")
    results = journal["results"]
    ids = [r["id"] for r in results]
    if (
        journal["planned"] != len(expected)
        or journal["finished"] != len(expected)
        or len(ids) != len(expected)
        or len(set(ids)) != len(ids)
        or set(ids) != set(expected)
    ):
        raise ValueError("Journal does not cover the exact complete experiment plan")
    counts = dict(Counter(r["status"] for r in results))
    if journal["status_counts"] != counts:
        raise ValueError("Journal counts disagree with individual results")
    if any(r["status"] != PASSED for r in results):
        raise ValueError("Failed or unresolved planned accounts cannot be excluded")
    for obj in (journal, plan):
        if obj.get("holdout_accessed", True) or obj.get(
            "primary_performance_accepted", True
        ):
            raise ValueError("Unsafe holdout or performance declaration")
    if plan.get("failed_accounts_excluded_from_leaderboards", True):
        raise ValueError("Plan must retain failed accounts")
    return expected


def verify_account(
    root, row, spec, snapshot_sha, engine_sha, auditor_sha, base_auditor_sha, cutoffs
):
    folder = root / "accounts" / row["id"]
    receipt = json.loads((folder / "receipt.json").read_text())
    acceptance = json.loads(
        (folder / "physical_accounting_acceptance.json").read_text()
    )
    assert receipt["spec"] == spec
    assert receipt["result"] == row["result"]
    assert receipt["snapshot_sha256"] == snapshot_sha
    assert receipt["source_sha256"] == engine_sha
    assert receipt["provisional"] and not receipt["holdout_accessed"]
    verify_cached_bundle(folder, receipt)
    assert acceptance == row["accounting_audit"]
    assert acceptance["account"] == spec["id"]
    assert acceptance["status"] == "PASSED_WORKING_PHYSICAL_ACCOUNTING"
    assert acceptance["receipt_sha256"] == digest(folder / "receipt.json")
    assert acceptance["source_sha256"] == auditor_sha
    assert acceptance["base_arithmetic_source_sha256"] == base_auditor_sha
    assert acceptance["known_financial_delisting_values_checked"]
    assert not acceptance["holdout_accessed"]
    assert not acceptance["primary_performance_accepted"]
    positions = pd.read_parquet(
        folder / "positions.parquet",
        columns=["security_id", "trade_date", "shares", "mark"],
    )
    claims = pd.read_parquet(folder / "claims.parquet")
    terminal_rows = terminal_stock_marks(positions, cutoffs, "shares")
    terminal_rows += terminal_stock_marks(claims, cutoffs, "stock_claim")
    return dict(
        id=spec["id"],
        receipt_sha256=digest(folder / "receipt.json"),
        acceptance_sha256=digest(folder / "physical_accounting_acceptance.json"),
        files_checked=len(receipt["files"]),
        known_closed_stock_rows_checked=terminal_rows,
    )


def audit(snapshot, matrix="all", workers=4):
    root = Path(snapshot).resolve()
    assert (
        root.parent
        == (ROOT / "data/processed/a_share_physical_replays_v58_working").resolve()
    )
    journal_path = root / f"{matrix}_matrix_status.json"
    journal = json.loads(journal_path.read_text())
    plans = list(root.glob(f"{matrix}_matrix_plan_*.json"))
    if len(plans) != 1:
        raise ValueError("Expected exactly one frozen plan for this matrix")
    plan = json.loads(plans[0].read_text())
    expected = complete_journal(journal, plan)
    assert len(expected) == (638 if matrix == "all" else 130)
    snapshot_sha = digest(root / "snapshot.json")
    assert plan["snapshot_sha256"] == snapshot_sha
    assert plan["source_sha256"] == digest(ROOT / "scripts/run_physical_matrix_v57.py")
    dependencies = root / "execution_input_dependencies.json"
    assert plan["execution_dependencies_sha256"] == digest(dependencies)
    pinned = json.loads(dependencies.read_text())
    assert pinned["snapshot_sha256"] == snapshot_sha
    for name, sha in pinned["files"].items():
        assert digest(ROOT / name) == sha, name
    numerical = json.loads((root / "snapshot.json").read_text())
    for name, sha in numerical["files"].items():
        assert digest(root / "inputs" / name) == sha, name
    auditor = digest(ROOT / "scripts/audit_physical_replay_v58.py")
    base_auditor = digest(ROOT / "scripts/audit_physical_replay_v57.py")
    engine = numerical["implementation_sha256"]["scripts/replay_physical_v57.py"]
    assert plan["auditor_sha256"] == base_auditor
    closures = pd.concat(
        [
            pd.read_csv(
                ROOT
                / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv"
            ),
            pd.read_csv(root / "inputs/closure_notices.csv"),
        ],
        ignore_index=True,
    ).dropna(subset=["closed_on"])
    # Date-only public information is usable strictly after its calendar date.
    # Portfolio observations are sessions, so weekends/holidays do not backdate it.
    closures["usable_on"] = pd.concat(
        [
            pd.to_datetime(closures.published_on) + pd.Timedelta(days=1),
            pd.to_datetime(closures.closed_on),
        ],
        axis=1,
    ).max(axis=1)
    cutoffs = closures.groupby("security_id").usable_on.min()

    def check(row):
        return verify_account(
            root,
            row,
            expected[row["id"]],
            snapshot_sha,
            engine,
            auditor,
            base_auditor,
            cutoffs,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(check, journal["results"]))
    # A partial or rewritten journal must not gain acceptance after inspection.
    journal_sha = digest(journal_path)
    assert json.loads(journal_path.read_text()) == journal
    result = dict(
        status="COMPLETE_MATRIX_LINEAGE_AND_LEDGER_RECEIPTS_VERIFIED",
        matrix=matrix,
        accounts_checked=len(checked),
        parquet_hashes_checked=sum(r["files_checked"] for r in checked),
        known_closed_stock_rows_checked=sum(
            r["known_closed_stock_rows_checked"] for r in checked
        ),
        plan_sha256=digest(plans[0]),
        journal_sha256=journal_sha,
        snapshot_sha256=snapshot_sha,
        source_sha256=digest(__file__),
        auditor_sha256=auditor,
        base_auditor_sha256=base_auditor,
        account_receipts=sorted(checked, key=lambda r: r["id"]),
        holdout_accessed=False,
        primary_performance_accepted=False,
        production_approved=False,
    )
    write_json(root / f"{matrix}_matrix_integrity.json", result)
    print(
        result["status"],
        len(checked),
        "accounts; final performance not accepted",
        flush=True,
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--matrix", choices=("core", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    audit(args.snapshot, args.matrix, args.workers)
