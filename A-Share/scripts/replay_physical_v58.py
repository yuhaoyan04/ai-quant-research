"""Separate physical release with issuer-reviewed exchange-exit dates.

Reuse the unchanged v57 matching/account engine and v55 forecasts. Old working
accounts remain diagnostic; do not edit their live engine or frozen source tape.
"""

from datetime import date
import hashlib
import json
from pathlib import Path

import replay_physical_v57 as physical
from physical_account_v56 import PhysicalAccount
from quant_research.ingest import ROOT
from quant_research.listing_status import (
    read_listing_notices,
    restrictions_at,
    ListingRestrictions,
)
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

BASE = ROOT / "data/processed/a_share_physical_replays_v58_working"
SOURCE = ROOT / "data/processed/a_share_entitlements_v56/closure_reviews"
original_setup = physical.setup


def merged_restrictions(days, original, notices):
    result = {}
    for day in days:
        extra = restrictions_at(notices, day)
        old = original[day]
        if not extra.no_buy.issubset(old.no_buy):
            raise ValueError(
                "Closure overlay changes the historical signal universe; reprepare factors/model inputs before reuse"
            )
        result[day] = ListingRestrictions(old.no_buy, old.closed | extra.closed)
    return result


class KnownTerminalAccount(PhysicalAccount):
    def values(self, prices=None):
        marks = dict(self.prices)
        if prices is not None:
            marks.update(prices)
        closed = (
            physical.CTX.get("restrictions", {})
            .get(self.day, ListingRestrictions())
            .closed
        )
        for sid, q in self.economic_positions().items():
            if sid in closed and q >= 0:
                marks[sid] = 0.0
        # A known worthless long cannot inflate rebalance NAV using a stale
        # quote. Short liabilities retain the conservative carry policy.
        return super().values(marks)


def setup():
    # The base setup writes its own input snapshot. Isolate that preparation
    # namespace so an ongoing v57 worker never sees its manifest rewritten.
    physical.BASE = BASE / "setup_only"
    original_setup()
    prepared = physical.P
    parent = json.loads((prepared / "snapshot.json").read_text())
    files = dict(parent["files"])
    additions = {
        name: SOURCE / name for name in ("closure_notices.csv", "closure_reviews.json")
    }
    additions.update(
        {
            name: physical.EVIDENCE / name
            for name in (
                "withdrawn_distribution_schedules.json",
                "rights_exact_terms_candidate.json",
                "rights_exact_terms_comparison.csv",
            )
        }
    )
    files.update({name: digest(path) for name, path in additions.items()})
    review = json.loads(additions["closure_reviews.json"].read_text())
    assert (
        not review["holdout_accessed"]
        and review["overlay_sha256"] == files["closure_notices.csv"]
    )
    for r in review["records"]:
        assert digest(ROOT / r["pdf_path"]) == r["pdf_sha256"]
    withdrawn = json.loads(
        additions["withdrawn_distribution_schedules.json"].read_text()
    )
    assert not withdrawn["holdout_accessed"]
    for row in withdrawn["records"]:
        assert row["notice_date"] < row["record_date"] < row["ex_date"]
        for proof in (row, row["replacement_evidence"]):
            assert digest(ROOT / proof["pdf_path"]) == proof["pdf_sha256"]
    exact = json.loads(additions["rights_exact_terms_candidate.json"].read_text())
    assert exact["output_sha256"] == files["rights_working.parquet"]
    impl = dict(parent["implementation_sha256"])
    impl[str(Path(__file__).relative_to(ROOT))] = digest(__file__)
    key = hashlib.sha256(
        json.dumps(dict(files=files, implementation=impl), sort_keys=True).encode()
    ).hexdigest()[:16]
    physical.P = BASE / f"snapshot_{key}"
    physical.BASE = BASE
    (physical.P / "inputs").mkdir(parents=True, exist_ok=True)
    for name, sha in files.items():
        source = additions.get(name, prepared / "inputs" / name)
        target = physical.P / "inputs" / name
        if not target.exists():
            target.write_bytes(source.read_bytes())
        assert digest(target) == sha and digest(source) == sha
    notices = read_listing_notices(
        physical.P / "inputs/closure_notices.csv", date(2024, 12, 31)
    )
    original = physical.CTX["restrictions"]
    physical.CTX["restrictions"] = merged_restrictions(
        physical.CTX["days"], original, notices
    )
    physical.PhysicalAccount = KnownTerminalAccount
    write_json(
        physical.P / "snapshot.json",
        dict(
            parent,
            files=files,
            implementation_sha256=impl,
            terminal_overlay_source_sha256=digest(__file__),
            signal_universe_unchanged_all_sessions=True,
            fits_reused_without_retraining=True,
            terminal_policy="Financial delisting: zero long value when legal exit and public notice availability both hold; retain short liabilities. No merger zeroing.",
        ),
    )
    write_json(
        BASE / "active_snapshot.json", dict(path=str(physical.P), provisional=True)
    )
    print(
        "Closure overlay applied; no-buy universe identical on all",
        len(original),
        "sessions",
        flush=True,
    )
