"""Separate canonical decimal terms from the source's per-ten-share quota.

Never round an arbitrary financial entitlement to a guessed precision. Parse
the source JSON number as Decimal, divide the actual per-ten offer by Decimal
10, and retain the original vendor value. This writes a candidate, never the
numerical inputs of an ongoing account run.
"""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_entitlements_v56"


def exact_terms(per_ten, subscription_price):
    try:
        numerator = Decimal(str(per_ten))
        price = Decimal(str(subscription_price))
    except InvalidOperation as error:
        raise ValueError("Missing or invalid issuer offer terms") from error
    if not numerator.is_finite() or not price.is_finite() or min(numerator, price) <= 0:
        raise ValueError("Offer terms must be finite and strictly positive")
    return numerator / Decimal(10), price


def main(source=None):
    current = Path(source) if source is not None else P / "rights_working.parquet"
    frame = pd.read_parquet(current)
    corrected, comparisons = [], []
    for row in frame.to_dict("records"):
        source = P / "rights_cninfo" / f"{row['code']}.json"
        raw = json.loads(source.read_text(), parse_float=Decimal)
        matching = [
            r for r in raw["records"] if str(r.get("F011D"))[:10] == row["record_date"]
        ]
        assert matching and raw["ok"]
        terms = {exact_terms(r.get("F004N"), r.get("F005N")) for r in matching}
        if len(terms) != 1:
            raise ValueError(
                f"Conflicting exact original source terms: {row['event_id']}"
            )
        quota, price = terms.pop()
        old = Decimal(row["actual_quota_per_share"])
        assert abs(old - quota) < Decimal("0.0000001")
        assert Decimal(row["subscription_price"]) == price
        corrected.append(
            dict(row, actual_quota_per_share=str(quota), subscription_price=str(price))
        )
        comparisons.append(
            dict(
                event_id=row["event_id"],
                record_date=row["record_date"],
                original_quota=str(old),
                canonical_quota=str(quota),
                subscription_price=str(price),
                numerical_representation_changed=old != quota,
                source_path=str(source.relative_to(ROOT)),
                source_sha256=digest(source),
            )
        )
    out = P / "rights_exact_offer_terms.parquet"
    pd.DataFrame(corrected).to_parquet(out, index=False)
    pd.DataFrame(comparisons).to_csv(
        P / "rights_exact_terms_comparison.csv", index=False
    )
    write_json(
        P / "rights_exact_terms_candidate.json",
        dict(
            status="SEPARATE_CANDIDATE_CURRENT_ACCOUNT_INPUTS_UNCHANGED",
            input_sha256=digest(current),
            input_path=str(current.resolve().relative_to(ROOT)),
            output_sha256=digest(out),
            event_count=len(corrected),
            changed=sum(r["numerical_representation_changed"] for r in comparisons),
            changed_research_period=sum(
                r["numerical_representation_changed"]
                and "2020-01-01" <= r["record_date"] < "2025-01-01"
                for r in comparisons
            ),
            direct_decimal_source_json=True,
            arbitrary_quota_rounding=False,
            source_sha256=digest(__file__),
            holdout_accessed=False,
        ),
    )
    print("Exact decimal candidate prepared", len(corrected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    main(parser.parse_args().source)
