"""Independent scope/date/price-scale audit; no reserved prices or model runs."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.corporate_action_evidence import corroborate_connections
from fit_rich_factor_study import write_json


P = ROOT / "data/processed/a_share_actions_v59"
DATA = ROOT / "data/processed/a_share_audited_research_v54"


def main():
    release = json.loads((DATA / "release.json").read_text())
    def verify(item):
        name, sha = item
        assert digest(ROOT / name) == sha, name
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(verify, release["files"].items()))
    audit = pd.read_csv(DATA / "action_audit.csv")
    unknown = audit.loc[audit.action_evidence.eq("unconfirmed_break")].copy()
    changes = unknown.loc[unknown.reference_ratio.notna()].copy()
    unknown.to_csv(P / "reference_break_inventory.csv", index=False)
    changes.to_csv(P / "unconfirmed_reference_changes.csv", index=False)
    proof = pd.read_parquet(DATA / "dated_action_proofs.parquet")
    audit_key = ["instrument_id", "trade_date"]
    proved_keys = pd.MultiIndex.from_frame(proof[audit_key])
    accepted = audit.loc[audit.adjustment_accepted & audit.reference_ratio.sub(1).abs().gt(1e-10)]
    normal = accepted.loc[accepted.action_evidence.ne("primary_document")]
    assert pd.MultiIndex.from_frame(normal[audit_key]).isin(proved_keys).all()
    # A connection after suspension is applied once on the first observable
    # resumption quote; the underlying event date is preserved separately.
    events = proof.assign(ex_date=proof.effective_dates.str.split(",")).explode("ex_date")
    assert events.ex_date.gt(events.previous_date).all()
    assert events.ex_date.le(events.trade_date).all()
    assert events.trade_date.lt("2025-01-01").all()
    suspended = events.loc[events.ex_date.ne(events.trade_date)]
    suspended.to_csv(P / "suspended_action_dates.csv", index=False)
    h = pd.read_parquet(DATA / "history.parquet", columns=[
        "instrument_id", "security_id", "trade_date", "observed_trade", "open", "close",
        "pre_close", "qfq_multiplier", "qfq_status", "qfq_segment_start_session",
        "qfq_history_multiplier", "session_id"])
    assert h.trade_date.max() < pd.Timestamp("2025-01-01")
    g = h.loc[h.observed_trade].sort_values(["security_id", "trade_date"]).copy()
    prev = g.groupby("security_id").close.shift()
    prevq = g.groupby("security_id").qfq_multiplier.shift()
    g["previous_date"] = g.groupby("security_id").trade_date.shift()
    g["previous_close"] = prev
    g["reference_ratio"] = g.pre_close/prev
    linked = g.qfq_status.eq("linked")
    implied = g.close * g.qfq_multiplier / (prev * prevq) - 1
    published = g.close / g.pre_close - 1
    np.testing.assert_allclose(implied.loc[linked], published.loc[linked], atol=2e-12, rtol=2e-12)
    scaled = g.loc[linked & g.qfq_history_multiplier.sub(1).abs().gt(1e-10)].copy()
    primary = pd.read_parquet(DATA / "evidence/dividend_events.parquet").rename(columns={"code": "instrument_id"})
    primary = primary.loc[primary.dividOperateDate.str.len().eq(10)].copy()
    primary["trade_date"] = pd.to_datetime(primary.dividOperateDate)
    for name in ("dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"):
        primary[name] = pd.to_numeric(primary[name], errors="coerce").fillna(0)
    supported, fresh = corroborate_connections(scaled, primary,
        pd.read_parquet(DATA / "evidence/supplemental_actions.parquet"),
        .010001+2e-6*scaled.previous_close.abs().to_numpy(), return_proof=True)
    explicit = {(r["instrument_id"],r["date"]): r for r in
        json.loads((DATA / "evidence/manual/manifest.json").read_text())}
    for row in scaled.loc[~supported].itertuples():
        document = explicit[(row.instrument_id,str(row.trade_date.date()))]
        assert document["verified_pdf"] and digest(ROOT / document["local_file"]) == document["sha256"]
        reference = ((row.previous_close-document["cash"])/(1+document["bonus"])
                     if "cash" in document else document["reference"])
        assert abs(reference-row.pre_close) <= .010001+2e-6*abs(row.previous_close)
    assert len(fresh) == len(proof) and len(scaled) == len(accepted)
    fresh.to_parquet(P / "fresh_dated_action_proofs.parquet",index=False)
    ordinary = linked & g.qfq_history_multiplier.sub(1).abs().lt(1e-10)
    jumps = g.loc[ordinary].copy()
    jumps["opening_gap"] = jumps.open / jumps.pre_close - 1
    examples = jumps.loc[jumps.opening_gap.abs().ge(.05)].sort_values("opening_gap")
    pd.concat([examples.head(3), examples.tail(3)]).to_csv(P / "ordinary_opening_gap_controls.csv", index=False)
    # A full legacy page is a coverage alarm, never evidence of delisting.
    groups = h.groupby("instrument_id").trade_date.agg(["min", "max", "size"])
    full_page = groups.loc[groups["size"].eq(2000) & groups["max"].lt("2024-12-31")]
    assert full_page.index.tolist() == ["sh.600387"]
    full_page.to_csv(P / "legacy_full_page_alarm.csv")
    registry = pd.read_parquet(P / "registry/distributions_working.parquet")
    cash = registry.loc[pd.to_numeric(registry.cash_per_share).gt(0)]
    stock = registry.loc[pd.to_numeric(registry.stock_per_share).gt(0)]
    review = json.loads((P / "reviewed_dates.json").read_text())
    for r in review["records"]:
        assert digest(ROOT / r["pdf_path"]) == r["pdf_sha256"]
        assert r["notice_date"] < r["record_date"] < r["ex_date"]
        if r.get("credit_source"):
            assert digest(ROOT / r["credit_source"]) == r["credit_source_sha256"]
    status = json.loads((P / "registry_status.json").read_text())
    result = dict(
        status="DATING_AND_EXISTING_SCALE_CHECKS_PASSED_NOT_FULL_DATASET_PROMOTION",
        frozen_parent_files_verified=len(release["files"]), accepted_nonidentity_connections=len(accepted),
        dated_proofs=len(proof), explicit_primary_exceptions=int(accepted.action_evidence.eq("primary_document").sum()),
        dated_connections_freshly_recomputed_from_terms=len(fresh),
        freshly_recomputed_proofs_sha256=digest(P / "fresh_dated_action_proofs.parquet"),
        unknown_records=len(unknown), missing_comparable_reference=int(unknown.reference_ratio.isna().sum()),
        real_unconfirmed_reference_changes=len(changes),
        real_unconfirmed_changes_by_year=changes.groupby(changes.trade_date.str[:4]).size().to_dict(),
        effective_date_occurrences=len(events), suspended_date_occurrences=len(suspended),
        suspended_connections=suspended[audit_key].drop_duplicates().shape[0],
        linked_adjusted_returns_recomputed=int(linked.sum()),
        max_return_scale_error=float((implied.loc[linked]-published.loc[linked]).abs().max()),
        unadjusted_ordinary_opening_gaps_over_5pct=len(examples),
        documented_cash_events=len(cash), payment_after_ex=int(cash.pay_date.gt(cash.ex_date).sum()),
        documented_stock_events=len(stock), listing_after_ex=int(stock.stock_listing_date.gt(stock.ex_date).sum()),
        new_date_reviews=status, holdout_outcomes_accessed=False,
        primary_reference_price_is_not_total_shareholder_wealth=True,
        auction_queue_and_borrow_contracts_not_observed=True,
        parent_release_sha256=digest(DATA / "release.json"), source_sha256=digest(__file__),
    )
    write_json(P / "precision_audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
