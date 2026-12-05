"""Reconcile actual offered quotas and dated rights cash/subscription schedules."""

from collections import defaultdict
from datetime import date
from decimal import Decimal
import json

import pandas as pd

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.rights_subscriptions import RightsIssue
from prepare_exact_rights_terms_v58 import exact_terms

FIELDS = dict(
    record_date="F011D",
    payment_start="F013D",
    payment_deadline="F014D",
    ex_date="F012D",
    listing_date="F038D",
)


def ds(value):
    return str(value)[:10] if value is not None else None


def load_rights(path):
    result = []
    for r in pd.read_parquet(path).to_dict("records"):
        result.append(
            RightsIssue(
                event_id=r["event_id"],
                security_id=r["security_id"],
                record_date=date.fromisoformat(r["record_date"]),
                payment_session=date.fromisoformat(r["payment_session"]),
                payment_deadline=date.fromisoformat(r["payment_deadline"]),
                ex_date=date.fromisoformat(r["ex_date"]),
                listing_date=date.fromisoformat(r["listing_date"]),
                quota_per_share=r["actual_quota_per_share"],
                subscription_price=r["subscription_price"],
                evidence=r["evidence"],
                subscription_unit=int(r["subscription_unit"]),
            )
        )
    return result


def main():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry")
    f = pd.read_parquet(P / "rights_calendar_candidates.parquet")
    calendar_path = ROOT / "data/a_share_full/calendar.parquet"
    c = pd.read_parquet(calendar_path, filters=[("cal_date", "<", "2025-01-01")])
    sessions = sorted(
        pd.to_datetime(c.loc[c.is_open.astype(str).eq("1"), "cal_date"]).dt.strftime(
            "%Y-%m-%d"
        )
    )
    other = defaultdict(list)
    for file in (P / "rights_cninfo").glob("*.json"):
        obj = json.loads(file.read_text(), parse_float=Decimal)
        if obj.get("ok"):
            for row in obj["records"]:
                other[obj["code"], ds(row.get("F011D"))].append((row, file))
    good, pending = [], []
    for row in f.to_dict("records"):
        try:
            matching = other[row["code"], row["record_date"]]
            if not matching:
                raise ValueError("cninfo_implementation_not_downloaded_or_missing")
            for values, file in matching:
                for field, source in FIELDS.items():
                    if (
                        values.get(source) is not None
                        and ds(values[source]) != row[field]
                    ):
                        raise ValueError(f"conflicting_{field}")
                if values.get("F004N") is None or values.get("F005N") is None:
                    raise ValueError("missing_implementation_quota_or_price")
                if abs(
                    Decimal(str(values["F004N"])) / 10
                    - Decimal(row["actual_quota_per_share"])
                ) > Decimal("0.0000001"):
                    raise ValueError("conflicting_actual_subscription_quota")
                if abs(
                    Decimal(str(values["F005N"])) - Decimal(row["subscription_price"])
                ) > Decimal("0.0000001"):
                    raise ValueError("conflicting_subscription_price")
            if not row["notice_date"] or row["notice_date"] > row["record_date"]:
                raise ValueError("original_offer_availability_needs_review")
            canonical = {
                exact_terms(values["F004N"], values["F005N"]) for values, _ in matching
            }
            if len(canonical) != 1:
                raise ValueError("conflicting_exact_source_offer_terms")
            quota, price = canonical.pop()
            # Preserve the source numerator as decimal; float division can
            # turn 2.8 / 10 into 0.27999999999999997 and lose a whole share.
            row["actual_quota_per_share"] = str(quota)
            row["subscription_price"] = str(price)
            candidates = [
                d
                for d in sessions
                if row["payment_start"] <= d <= row["payment_deadline"]
            ]
            if not candidates:
                raise ValueError("no_verified_payment_session")
            row["payment_session"] = candidates[-1]
            row["security_id"] = row["code"]
            row["event_id"] = f'{row["code"]}:{row["record_date"]}:rights'
            row["evidence"] += ";" + ";".join(
                str(file.relative_to(ROOT)) for _, file in matching
            )
            row["subscription_unit"] = 1
            RightsIssue(
                event_id=row["event_id"],
                security_id=row["security_id"],
                record_date=date.fromisoformat(row["record_date"]),
                payment_session=date.fromisoformat(row["payment_session"]),
                payment_deadline=date.fromisoformat(row["payment_deadline"]),
                ex_date=date.fromisoformat(row["ex_date"]),
                listing_date=date.fromisoformat(row["listing_date"]),
                quota_per_share=row["actual_quota_per_share"],
                subscription_price=row["subscription_price"],
                evidence=row["evidence"],
            )
            good.append(row)
        except (ValueError, TypeError) as error:
            pending.append(dict(row, reason=str(error)))
    pd.DataFrame(good).to_parquet(P / "rights_working.parquet", index=False)
    pd.DataFrame(pending).to_csv(P / "rights_review_queue.csv", index=False)
    save(
        P / "rights_registry_status.json",
        dict(
            status="WORKING_NOT_FROZEN",
            accepted=len(good),
            pending=len(pending),
            pending_reasons=pd.Series([r["reason"] for r in pending])
            .value_counts()
            .to_dict(),
            conditional_refund_date_not_treated_as_failure=True,
            issuer_fund_arrival_not_treated_as_share_credit=True,
            investor_quotas_not_aggregate_issuance_ratios=True,
            direct_decimal_per_ten_offer_conversion=True,
            investor_specific_subscription_costs_review_pending=True,
            failed_offers_and_borrowed_rights_contracts_review_pending=True,
            source_sha256=digest(__file__),
            calendar_sha256=digest(calendar_path),
            holdout_outcomes_accessed=False,
        ),
    )
    print("Rights registry", len(good), "pending", len(pending), flush=True)


if __name__ == "__main__":
    main()
