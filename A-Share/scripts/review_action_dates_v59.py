"""Reviewed issuer dates/actual terms, with duplicate-code protection.

This is an additive candidate registry. It does not silently overwrite the
registry pinned by completed account replays, or promote repaired market data.
Numbers are reviewed shareholder clauses, never inferred from price gaps.
"""

from datetime import date
from decimal import Decimal
import json
import re

import pandas as pd

from quant_research.documented_action_dates import (
    compact, consistent_event, date_tokens, labelled_date, shanghai_schedule, shanghai_cash_schedule,
)
from quant_research.historical_identifiers import intervals_from_history, resolve_at
from quant_research.ingest import ROOT
from quant_research.physical_entitlements import Distribution
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


OUT = ROOT / "data/processed/a_share_actions_v59"
PARENT = ROOT / "data/processed/a_share_entitlements_v56"
CORPUS = ROOT / "data/processed/a_share_actions_v52"
# Historical event key, actual gross cash/share, actual new
# shares/old share. Shares of the issuer's repurchase account are not held.
TERMS = {
    ("sh.600317", "2014-06-16"): (".529", "2"),
    ("sh.600346", "2019-06-27"): (".30", ".4"),
    ("sh.600481", "2015-09-09"): (".05", "1"),
    ("sh.600681", "2019-04-25"): (".5", ".4"),
    ("sh.603278", "2019-04-16"): (".11", ".4"),
    ("sh.603303", "2019-05-28"): (".213", ".2"),
    ("sh.603319", "2019-04-16"): (".37", ".3"),
    ("sh.603322", "2019-05-13"): (".1", ".4"),
    ("sh.603776", "2019-06-26"): (".27", ".4"),
    ("sh.603819", "2019-06-13"): (".4", ".4"),
    ("sh.603858", "2019-08-19"): ("1.614", ".3"),
    ("sh.603869", "2019-07-11"): (".32852", ".45"),
    ("sh.603879", "2019-06-06"): (".07", ".4"),
    ("sz.002044", "2019-07-10"): (".0531516", ".2"),
    ("sz.002050", "2019-05-10"): (".25", ".3"),
    ("sz.002559", "2019-05-29"): (".3", ".5"),
    ("sz.002602", "2019-06-06"): (".1", ".6"),
    ("sz.002776", "2019-07-03"): (".1", ".5"),
    ("sz.002831", "2019-05-13"): (".6", "1.2"),
    ("sz.300346", "2019-05-09"): (".04", ".5"),
    ("sz.300347", "2019-07-01"): (".35", ".5"),
    ("sz.300393", "2019-06-19"): (".4092613", ".5115766"),
    ("sz.300421", "2019-04-24"): (".4", ".9"),
    ("sz.300448", "2019-05-23"): (".049881", ".6983341"),
    ("sz.300469", "2019-07-19"): (".03", ".7"),
    ("sz.300497", "2019-06-06"): (".2", ".2"),
    ("sz.300639", "2019-04-30"): (".25", ".2"),
}
ALIAS_TERMS = {
    "2011-05-13": (".12", ".5"), "2012-05-23": (".08", "0"),
    "2013-06-21": (".08", ".3"), "2014-05-29": (".1", "0"),
    "2015-05-27": (".05", ".3"), "2016-05-25": (".08", ".5"),
    "2017-05-26": (".05", ".5"), "2018-05-16": (".05", "0"),
    "2019-05-24": (".045", "0"), "2020-08-11": (".049538", "0"),
    "2021-06-04": (".0504002", "0"), "2022-06-14": (".05", "0"),
    "2023-06-06": (".03", "0"),
}
REPAIRED_ISSUER_TERMS = {"2014-07-11": ".06", "2015-07-14": ".10",
    "2016-08-24": ".05", "2017-07-12": ".06", "2019-07-02": ".06",
    "2021-07-01": ".054", "2022-06-24": ".052"}


def notice_proof(corpus, code, ex, notice, cash, stock, record, *, vendor_code=None):
    art = notice["article_code"]
    pdf, txt = corpus / "pdf" / f"{art}.pdf", corpus / "text" / f"{art}.txt"
    receipt = json.loads(pdf.with_suffix(".json").read_text())
    assert receipt["ok"] and digest(pdf) == receipt["sha256"]
    text = txt.read_text()
    s = compact(text)
    assert code[3:] in s[:500], "Historical stock code must be printed by issuer"
    assert notice["notice_date"] < record < ex < "2025-01-01"
    assert record in date_tokens(text) and ex in date_tokens(text), (code, ex)
    if code.startswith("sh.") and code not in {"sh.600317", "sh.600481"} and ex >= "2017-01-01":
        dates = shanghai_cash_schedule(text) if Decimal(stock) == 0 else shanghai_schedule(text)
    else:
        dates = dict(record_date=record, ex_date=ex)
        if code.startswith("sh."):
            dates["pay_date"] = labelled_date(s, "现金红利发放日")
            if Decimal(stock) > 0:
                dates["stock_listing_date"] = labelled_date(s, "新增无限售条件流通股份上市(?:流通)?日")
        else:
            dates["pay_date"] = labelled_date(s, "(?:现金红利|股息)将于")
            if Decimal(stock) > 0:
                dates["stock_listing_date"] = labelled_date(s, "起始交易日")
    assert dates["record_date"] == record and dates["ex_date"] == ex
    # The reviewed pre-tax actual terms must occur numerically in the document.
    # This guard supports review, it is deliberately not a tax/term parser.
    numbers = {Decimal(m.group()) for m in re.finditer(r"\d+(?:\.\d+)?", s)}
    for value in (Decimal(cash), Decimal(stock)):
        if value:
            assert value in numbers or value * 10 in numbers, (code, ex, value)
    credit_evidence = {}
    if Decimal(stock) > 0:
        source = PARENT / "cninfo" / f"{vendor_code or code}.json"
        credit_dates = set()
        if source.exists():
            obj = json.loads(source.read_text())
            assert obj["ok"]
            credit_dates = {str(r["F025D"])[:10] for r in obj["records"]
                if str(r.get("F020D"))[:10] == ex and r.get("F025D")}
        if len(credit_dates) > 1:
            raise ValueError("Conflicting documented shareholder credit dates")
        # Preserve an explicit credit date from the retained vendor calendar;
        # it does not substitute for the separately reviewed listing date.
        if credit_dates:
            dates["stock_credit_date"] = credit_dates.pop()
            assert ex <= dates["stock_credit_date"] < "2025-01-01"
            credit_evidence = dict(credit_source=str(source.relative_to(ROOT)), credit_source_sha256=digest(source))
    return dict(code=code, **dates, **credit_evidence, cash_per_share=cash, stock_per_share=stock,
                notice_date=notice["notice_date"], article_code=art,
                pdf_path=str(pdf.relative_to(ROOT)), pdf_sha256=digest(pdf),
                text_sha256=digest(txt), url=receipt["url"],
                scope="Reviewed ordinary public-holder entitlement, gross of investor-specific tax")


def main():
    candidates = json.loads((OUT / "cached_calendar_candidates.json").read_text())
    queue_path = PARENT / "calendar_review_queue.csv"
    queue = pd.read_csv(queue_path)
    keys = {(r.code, r.ex_date): r for r in queue.itertuples()}
    proofs = []
    by_event = {(r["code"], r["ex_date"]): r for r in candidates}
    assert len(by_event) == len(candidates)
    for key, (cash, stock) in TERMS.items():
        r = by_event[key]
        ns = [n for n in r["notices"] if "更正公告" not in n["title"] and "已取消" not in n["title"]]
        assert len(ns) == 1
        record = keys[r["code"], r["ex_date"]].record_dates
        proof = notice_proof(CORPUS, r["code"], r["ex_date"], ns[0], cash, stock, record)
        proof["vendor_code"] = r["code"]
        proofs.append(proof)
    corpus = OUT / "issuer_notices"
    for ex, (cash, stock) in ALIAS_TERMS.items():
        qpath = corpus / "queries" / f"300114_{ex}.json"
        q = json.loads(qpath.read_text())
        notices = [n for n in q["notices"] if "实施" in n["title"] and "已取消" not in n["title"]]
        assert len(notices) == 1
        record = keys["sz.302132", ex].record_dates
        proof = notice_proof(corpus, "sz.300114", ex, notices[0], cash, stock, record, vendor_code="sz.302132")
        proof.update(vendor_code="sz.302132", identity_basis="Historical issuer code printed in this event's implementation PDF",
                     query_path=str(qpath.relative_to(ROOT)), query_sha256=digest(qpath))
        proofs.append(proof)
    for ex, cash in REPAIRED_ISSUER_TERMS.items():
        qpath = corpus / "queries" / f"600387_{ex}.json"
        q = json.loads(qpath.read_text())
        notices = [n for n in q["notices"] if "实施" in n["title"]]
        assert len(notices) == 1
        record = keys["sh.600387", ex].record_dates
        proof = notice_proof(corpus, "sh.600387", ex, notices[0], cash, "0", record)
        proof.update(vendor_code="sh.600387", identity_basis="Historical issuer code and newly recovered raw history; candidate overlay only",
                     query_path=str(qpath.relative_to(ROOT)), query_sha256=digest(qpath))
        proofs.append(proof)
    history_path = ROOT / "data/processed/a_share_audited_research_v54/history.parquet"
    repaired_history = OUT / "daily_patch/history.parquet"
    identities = pd.concat([pd.read_parquet(history_path, columns=["instrument_id", "security_id", "trade_date"]),
        pd.read_parquet(repaired_history, columns=["instrument_id", "security_id", "trade_date"])], ignore_index=True)
    intervals = intervals_from_history(identities)
    original_path = PARENT / "distributions_working.parquet"
    original = pd.read_parquet(original_path)
    rows = original.to_dict("records")
    by_key = {(r["security_id"], r["ex_date"]): r for r in rows}
    assert len(by_key) == len(rows)
    resolved, additions, duplicates = set(), [], []
    for proof in proofs:
        sid = resolve_at(intervals, proof["code"], proof["record_date"])
        event = Distribution(
            event_id=f"{sid}:{proof['ex_date']}:distribution", security_id=sid,
            record_date=date.fromisoformat(proof["record_date"]),
            ex_date=date.fromisoformat(proof["ex_date"]), pay_date=date.fromisoformat(proof["pay_date"]),
            stock_listing_date=date.fromisoformat(proof["stock_listing_date"]) if proof.get("stock_listing_date") else None,
            stock_credit_date=date.fromisoformat(proof["stock_credit_date"]) if proof.get("stock_credit_date") else None,
            cash_per_share=proof["cash_per_share"], stock_per_share=proof["stock_per_share"],
            evidence=proof["pdf_path"],
        )
        row = dict(event_id=event.event_id, security_id=sid, code=proof["code"],
                   record_date=proof["record_date"], ex_date=proof["ex_date"], pay_date=proof["pay_date"],
                   stock_listing_date=proof.get("stock_listing_date"), stock_credit_date=proof.get("stock_credit_date"),
                   cash_per_share=str(event.cash_per_share), stock_per_share=str(event.stock_per_share),
                   evidence=proof["pdf_path"], terms_basis=event.terms_basis,
                   cross_source_terms_checked=False, primary_actual_terms_review_applied=True)
        key = sid, proof["ex_date"]
        if key in by_key:
            consistent_event(by_key[key], row)
            duplicates.append(dict(vendor_code=proof["vendor_code"], code=proof["code"], ex_date=proof["ex_date"], disposition="existing_economic_credit_not_added_twice"))
        else:
            rows.append(row)
            by_key[key] = row
            additions.append(row)
        proof["security_id"] = sid
        resolved.add((proof["vendor_code"], proof["ex_date"]))
    assert len(rows) == len(original) + len(additions)
    remaining = queue.loc[[(r.code, r.ex_date) not in resolved for r in queue.itertuples()]]
    registry = OUT / "registry"
    registry.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(registry / "distributions_working.parquet", index=False)
    remaining.to_csv(registry / "calendar_review_queue.csv", index=False)
    pd.DataFrame(additions).to_parquet(registry / "added_distributions.parquet", index=False)
    write_json(OUT / "reviewed_dates.json", dict(records=proofs, alias_duplicates=duplicates,
        source_sha256=digest(__file__), parser_sha256=digest(ROOT / "src/quant_research/documented_action_dates.py"),
        holdout_outcomes_accessed=False))
    # Recent alias rows were already credited under the old code. New recent
    # cashflows belong only to the recovered issuer, still an overlay candidate.
    recent = [r for r in additions if r["ex_date"] >= "2020-01-01"]
    assert all(r["security_id"] == "sh.600387" for r in recent)
    write_json(OUT / "registry_status.json", dict(
        status="ADDITIVE_DATE_REVIEW_NOT_FULL_DATA_PROMOTION", reviewed_events=len(proofs),
        added_economic_distributions=len(additions), duplicate_aliases_not_double_paid=len(duplicates),
        old_accepted=len(original), accepted=len(rows), old_pending=len(queue), pending=len(remaining),
        recent_new_cashflows=len(recent), parent_registry_sha256=digest(original_path),
        candidate_repaired_history_sha256=digest(repaired_history),
        parent_pending_sha256=digest(queue_path), frozen_data_changed=False,
        holdout_outcomes_accessed=False, source_sha256=digest(__file__),
        files={str(p.relative_to(ROOT)): digest(p) for p in registry.iterdir() if p.is_file()},
    ))
    print("Reviewed dated events", len(proofs), "new credits", len(additions), "aliases already paid", len(duplicates), "remaining", len(remaining), flush=True)


if __name__ == "__main__":
    main()
