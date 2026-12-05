"""Reconcile actual distribution terms without inventing missing settlement dates.

This produces a working registry plus an explicit pending queue, NOT a release.
Reference-price corrections are deliberately not used as shareholder quantities.
"""

from collections import defaultdict
from datetime import date
from decimal import Decimal
import json
import fcntl

import pandas as pd

from collect_entitlement_calendar_v56 import P, PARENT, BULK, save
from quant_research.ingest import ROOT
from quant_research.physical_entitlements import Distribution
from quant_research.research_review import digest
from quant_research.historical_identifiers import intervals_from_history, resolve_at
from quant_research.distribution_terms import resolve_terms


def num(value):
    if value is None or str(value).strip() in {"", "nan", "None"}:
        return Decimal(0)
    return Decimal(str(value))


def iso(value):
    text = str(value)[:10]
    if text in {"", "None", "nan", "NaT", "<NA>"}:
        return None
    return date.fromisoformat(text) if text else None


def withdrawn_schedule_key(row):
    """A withdrawal before registration cancels this schedule, not later cash."""
    notice, record, ex = (
        iso(row.get(name)) for name in ("notice_date", "record_date", "ex_date")
    )
    if (
        row.get("effect") != "withdraw_implementation_before_record"
        or not row.get("pdf_path")
        or not row.get("pdf_sha256")
        or None in (notice, record, ex)
        or not notice < record < ex < date(2025, 1, 1)
    ):
        raise ValueError(
            "Withdrawal requires primary evidence strictly before record date"
        )
    return row["code"], row["ex_date"]


def reconcile(rows, nominal, security_id):
    """All rows refer to one code/ex-date. Conflicts require another source."""

    def merged_date(name):
        present = {iso(row.get(name)) for row in rows} - {None}
        if len(present) > 1:
            raise ValueError(f"conflicting_{name}")
        return next(iter(present)) if present else None

    record = merged_date("dividRegistDate")
    ex = merged_date("dividOperateDate")
    pay = merged_date("dividPayDate")
    listing = merged_date("dividStockMarketDate")
    credit = merged_date("stock_credit_date")
    cash, stock = resolve_terms(rows, nominal)
    if record is None:
        raise ValueError("missing_record_date")
    if not cash and not stock:
        raise ValueError("no_positive_distribution")
    evidence = ";".join(sorted({r["source_path"] for r in rows}))
    return Distribution(
        event_id=f"{security_id}:{ex}:distribution",
        security_id=security_id,
        record_date=record,
        ex_date=ex,
        pay_date=pay,
        stock_listing_date=listing,
        stock_credit_date=credit,
        cash_per_share=cash,
        stock_per_share=stock,
        evidence=evidence,
    )


def load_registry(path):
    frame = pd.read_parquet(path)
    result = []
    for r in frame.to_dict("records"):
        result.append(
            Distribution(
                event_id=r["event_id"],
                security_id=r["security_id"],
                record_date=iso(r["record_date"]),
                ex_date=iso(r["ex_date"]),
                pay_date=iso(r.get("pay_date")),
                stock_listing_date=iso(r.get("stock_listing_date")),
                stock_credit_date=iso(r.get("stock_credit_date")),
                cash_per_share=r["cash_per_share"],
                stock_per_share=r["stock_per_share"],
                evidence=r["evidence"],
            )
        )
    return result


def main():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry; use another version")
    P.mkdir(parents=True, exist_ok=True)
    withdrawn = {}
    withdrawal_path = P / "withdrawn_distribution_schedules.json"
    if withdrawal_path.exists():
        for row in json.loads(withdrawal_path.read_text())["records"]:
            key = withdrawn_schedule_key(row)
            assert digest(ROOT / row["pdf_path"]) == row["pdf_sha256"]
            assert key not in withdrawn
            withdrawn[key] = row
    primary_cash = {}
    for review_path in (
        P / "actual_cash_reviews.json",
        P / "actual_distribution_reviews.json",
    ):
        if not review_path.exists():
            continue
        for row in json.loads(review_path.read_text())["records"]:
            assert digest(ROOT / row["pdf_path"]) == row["pdf_sha256"]
            if row.get("credit_source"):
                assert (
                    digest(ROOT / row["credit_source"]) == row["credit_source_sha256"]
                )
            assert row["notice_date"] < row["record_date"] < row["ex_date"]
            key = (row["code"], row["ex_date"])
            assert (
                key not in primary_cash
            ), "Overlapping primary reviews require reconciliation"
            primary_cash[key] = dict(
                row, review_path=str(review_path.relative_to(ROOT))
            )
    bulk = pd.read_parquet(BULK)
    bulk = bulk.loc[bulk.SECUCODE.str.endswith((".SH", ".SZ"))].copy()
    bulk["code"] = bulk.SECUCODE.str[-2:].str.lower() + "." + bulk.SECURITY_CODE
    nominal = defaultdict(list)
    for row in bulk.to_dict("records"):
        nominal[row["code"], row["EX_DIVIDEND_DATE"][:10]].append(row)
    candidates, sources = defaultdict(list), {}
    # New successful responses supersede exact legacy symbol-year requests.
    files = {f.name: f for f in (PARENT / "dividends").glob("*.json")}
    files.update({f.name: f for f in (P / "baostock").glob("*.json")})
    for file in files.values():
        obj = json.loads(file.read_text())
        if obj.get("error_code") != "0":
            continue
        path = str(file.relative_to(ROOT))
        sources[path] = digest(file)
        for values in obj["rows"]:
            row = dict(zip(obj["fields"], values))
            ex = row.get("dividOperateDate", "")
            if "2006-01-01" <= ex < "2025-01-01":
                candidates[row["code"], ex].append(
                    dict(row, source_path=path, source_kind="baostock")
                )
    # Complementary sparse fields are combined only when dates/actual terms
    # agree. A share-credit date never fills the separate listing-date field.
    for source in ("cninfo", "sina_calendar"):
        for file in (P / source).glob("*.json"):
            obj = json.loads(file.read_text())
            if not obj.get("ok"):
                continue
            path = str(file.relative_to(ROOT))
            sources[path] = digest(file)
            for raw in obj["records"]:
                if source == "cninfo":
                    row = dict(
                        code=obj["code"],
                        dividOperateDate=raw["F020D"],
                        dividRegistDate=raw.get("F018D"),
                        dividPayDate=raw.get("F023D"),
                        stock_credit_date=raw.get("F025D"),
                        dividCashPsBeforeTax=str(num(raw.get("F012N")) / 10),
                        dividStocksPs=str(num(raw.get("F010N")) / 10),
                        dividReserveToStockPs=str(num(raw.get("F011N")) / 10),
                        leg_type=raw.get("F044V"),
                        leg_id=str(
                            (raw.get("F044V"), raw.get("F001V"), raw.get("F006D"))
                        ),
                    )
                else:
                    row = dict(
                        code=obj["code"],
                        dividOperateDate=raw["ex_date"],
                        dividRegistDate=raw.get("record_date"),
                        dividStockMarketDate=raw.get("stock_listing_date"),
                        dividCashPsBeforeTax=str(num(raw.get("cash_per_ten")) / 10),
                        dividStocksPs=str(num(raw.get("bonus_per_ten")) / 10),
                        dividReserveToStockPs=str(num(raw.get("reserve_per_ten")) / 10),
                    )
                ex = str(row["dividOperateDate"])[:10]
                assert "2006-01-01" <= ex < "2025-01-01"
                candidates[row["code"], ex].append(
                    dict(row, source_path=path, source_kind=source)
                )
    # Stable identifiers are resolved from research history, not today's list.
    mapping = pd.read_parquet(
        ROOT / "data/processed/a_share_audited_research_v54/history.parquet",
        columns=["instrument_id", "security_id", "trade_date"],
    )
    identities = intervals_from_history(mapping)
    good, pending, overridden, withdrawn_rows = [], [], [], []
    for key in sorted(set(nominal) | set(candidates) | set(primary_cash)):
        code, ex = key
        if key in withdrawn:
            withdrawn_rows.append(
                dict(
                    code=code,
                    ex_date=ex,
                    primary_withdrawal=withdrawn[key],
                    preserved_original_vendor_rows=candidates[key],
                    preserved_original_bulk_rows=nominal[key],
                )
            )
            continue
        sid = None
        known_record_dates = sorted(
            {
                str(r.get("dividRegistDate") or "")[:10]
                for r in candidates[key]
                if r.get("dividRegistDate")
            }
            | {
                str(r.get("EQUITY_RECORD_DATE") or "")[:10]
                for r in nominal[key]
                if r.get("EQUITY_RECORD_DATE")
            }
        )
        if not candidates[key] and key not in primary_cash:
            pending.append(
                dict(code=code, ex_date=ex, reason="calendar_not_downloaded")
            )
            continue
        try:
            proof = primary_cash.get(key)
            identity_date = (
                proof["record_date"]
                if proof
                else known_record_dates[0] if known_record_dates else ex
            )
            sid = resolve_at(identities, code, identity_date)
            if proof:
                assert num(proof["stock_per_share"]) > 0 or all(
                    num(r.get("dividStocksPs")) + num(r.get("dividReserveToStockPs"))
                    == 0
                    for r in candidates[key]
                ), "Cash-only primary review must not erase a stock entitlement"
                event = Distribution(
                    event_id=f"{sid}:{ex}:distribution",
                    security_id=sid,
                    record_date=iso(proof["record_date"]),
                    ex_date=iso(ex),
                    pay_date=iso(proof["pay_date"]),
                    cash_per_share=proof["cash_per_share"],
                    stock_per_share=proof["stock_per_share"],
                    stock_listing_date=iso(proof.get("stock_listing_date")),
                    stock_credit_date=iso(proof.get("stock_credit_date")),
                    evidence=proof["review_path"] + ";" + proof["pdf_path"],
                )
                overridden.append(
                    dict(
                        code=code,
                        ex_date=ex,
                        primary_proof=proof,
                        preserved_original_vendor_rows=candidates[key],
                        preserved_original_bulk_rows=nominal[key],
                    )
                )
            else:
                event = reconcile(candidates[key], nominal[key], sid)
            good.append(
                dict(
                    event_id=event.event_id,
                    security_id=event.security_id,
                    code=code,
                    record_date=str(event.record_date),
                    ex_date=str(event.ex_date),
                    pay_date=str(event.pay_date) if event.pay_date else None,
                    stock_listing_date=(
                        str(event.stock_listing_date)
                        if event.stock_listing_date
                        else None
                    ),
                    stock_credit_date=(
                        str(event.stock_credit_date)
                        if event.stock_credit_date
                        else None
                    ),
                    cash_per_share=str(event.cash_per_share),
                    stock_per_share=str(event.stock_per_share),
                    evidence=event.evidence,
                    terms_basis=event.terms_basis,
                    cross_source_terms_checked=bool(nominal[key]) and not bool(proof),
                    primary_actual_terms_review_applied=bool(proof),
                )
            )
        except (ValueError, ArithmeticError) as error:
            pending.append(
                dict(
                    code=code,
                    security_id=sid,
                    ex_date=ex,
                    reason=str(error),
                    record_dates=";".join(known_record_dates),
                    cash_component_present=any(
                        num(r.get("dividCashPsBeforeTax")) > 0 for r in candidates[key]
                    )
                    or any(num(r.get("PRETAX_BONUS_RMB")) > 0 for r in nominal[key]),
                )
            )
    # Readers must see a complete file, never a partly-written parquet/CSV.
    temporary = P / "distributions_working.parquet.tmp"
    pd.DataFrame(good).to_parquet(temporary, index=False)
    temporary.replace(P / "distributions_working.parquet")
    unresolved = pd.DataFrame(pending)
    temporary = P / "calendar_review_queue.csv.tmp"
    unresolved.to_csv(temporary, index=False)
    temporary.replace(P / "calendar_review_queue.csv")
    save(
        P / "primary_distribution_override_reconciliation.json",
        dict(
            records=overridden,
            count=len(overridden),
            scope="Explicit issuer-reviewed actual shareholder cash/stock/dates; superseded/partial vendor values retained for review, never summed indiscriminately",
            holdout_outcomes_accessed=False,
        ),
    )
    save(
        P / "withdrawn_schedule_reconciliation.json",
        dict(records=withdrawn_rows, holdout_accessed=False),
    )
    if withdrawal_path.exists():
        sources[str(withdrawal_path.relative_to(ROOT))] = digest(withdrawal_path)
    status = dict(
        status="WORKING_NOT_FROZEN",
        accepted_distributions=len(good),
        pending=len(pending),
        pending_reasons=(
            unresolved.reason.value_counts().to_dict() if len(unresolved) else {}
        ),
        expected_scope="Ordinary distributions only; rights/restructuring require their own primary records",
        holdout_outcomes_accessed=False,
        bulk_source_sha256=digest(BULK),
        files=sources,
        source_sha256=digest(__file__),
        primary_actual_distribution_reviews=len(overridden),
        withdrawn_before_record_schedules=len(withdrawn_rows),
        terms_resolver_sha256=digest(ROOT / "src/quant_research/distribution_terms.py"),
        output_sha256={
            name: digest(P / name)
            for name in ("distributions_working.parquet", "calendar_review_queue.csv")
        },
    )
    save(P / "registry_status.json", status)
    print({k: v for k, v in status.items() if k != "files"}, flush=True)


if __name__ == "__main__":
    P.mkdir(parents=True, exist_ok=True)
    with (P / ".registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
