"""Compare action-proof dates with actual shareholder calendars, without returns.

Collector success or an empty vendor response cannot establish coverage. This
inventory is independent of strategy holdings and includes suspended effective
dates that only appear in a later reference-price connection.
"""

import re

import pandas as pd

from collect_entitlement_calendar_v56 import save
from quant_research.ingest import ROOT
P = ROOT / "data/processed/a_share_entitlements_v60"
from quant_research.historical_identifiers import intervals_from_history, resolve_at
from quant_research.ingest import ROOT
from quant_research.research_review import digest


def main():
    history = ROOT / "data/processed/a_share_audited_research_v60/history.parquet"
    proof = (
        ROOT / "data/processed/a_share_audited_research_v60/dated_action_proofs.parquet"
    )
    identities = intervals_from_history(
        pd.read_parquet(history, columns=["instrument_id", "security_id", "trade_date"])
    )
    files = [
        P / name
        for name in (
            "distributions_working.parquet",
            "rights_working.parquet",
            "restructuring_reviews.parquet",
            "calendar_review_queue.csv",
        )
    ]
    hashes = {p.name: digest(p) for p in files}
    ordinary, rights, zero = [pd.read_parquet(p) for p in files[:3]]
    by_code = {
        (r.code, r.ex_date): "ordinary_distribution" for r in ordinary.itertuples()
    }
    by_code.update({(r.code, r.ex_date): "paid_rights" for r in rights.itertuples()})
    by_sid = {
        (r.security_id, str(r.ex_date)[:10]): "ordinary_distribution"
        for r in ordinary.itertuples()
    }
    by_sid.update(
        {
            (r.security_id, str(r.ex_date)[:10]): "paid_rights"
            for r in rights.itertuples()
        }
    )
    by_sid.update(
        {
            (
                r.security_id,
                str(r.ex_date)[:10],
            ): "reviewed_zero_original_holder_allocation"
            for r in zero.itertuples()
        }
    )
    pending = pd.read_csv(files[-1])
    reasons = {(r.code, r.ex_date): r.reason for r in pending.itertuples()}
    rows = []
    for r in pd.read_parquet(proof).itertuples():
        if not r.instrument_id.startswith(("sh.", "sz.")):
            continue
        for ex in sorted(set(re.findall(r"\d{4}-\d{2}-\d{2}", str(r.effective_dates)))):
            connection_day = str(r.trade_date)[:10]
            try:
                sid = resolve_at(identities, r.instrument_id, connection_day)
            except ValueError:
                sid = None
            status = by_code.get(
                (r.instrument_id, ex),
                by_sid.get((sid, ex), "missing_actual_entitlement"),
            )
            rows.append(
                dict(
                    code=r.instrument_id,
                    security_id=sid,
                    ex_date=ex,
                    reference_connection_date=connection_day,
                    reference_proof_source=r.source,
                    status=status,
                    pending_reason=(
                        reasons.get((r.instrument_id, ex), "")
                        if status == "missing_actual_entitlement"
                        else ""
                    ),
                )
            )
    frame = pd.DataFrame(rows).drop_duplicates(
        ["code", "ex_date", "reference_connection_date"]
    )
    recent = frame.loc[frame.reference_connection_date.ge("2020-01-01")]
    frame.to_csv(P / "reference_vs_entitlements_inventory.csv", index=False)
    recent.loc[recent.status.eq("missing_actual_entitlement")].to_csv(
        P / "research_entitlement_inventory_gaps.csv", index=False
    )
    assert all(
        digest(p) == hashes[p.name] for p in files
    ), "Registry changed during inventory; rerun"
    status = dict(
        status="INVENTORY_NOT_FINAL_DATA_ACCEPTANCE",
        rows=len(frame),
        recent_reference_connections=len(recent),
        recent_status=recent.status.value_counts().to_dict(),
        recent_missing_by_reason=recent.loc[
            recent.status.eq("missing_actual_entitlement"), "pending_reason"
        ]
        .value_counts()
        .to_dict(),
        input_sha256=hashes,
        proof_sha256=digest(proof),
        source_sha256=digest(__file__),
        rights_failures_mergers_and_borrow_contracts_not_certified=True,
        holdout_outcomes_accessed=False,
    )
    save(P / "entitlement_inventory.json", status)
    print(status, flush=True)


if __name__ == "__main__":
    main()
