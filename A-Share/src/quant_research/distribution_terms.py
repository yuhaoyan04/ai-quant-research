"""Reconcile separate same-day distribution legs, never duplicate revisions.

Annual/special/quarterly distributions can share an ex-date. Distinct CNINFO
leg identities establish components; an independent source must also cover
the full total. Partial vendor records corroborate components, not totals.
"""

from decimal import Decimal

TOL = Decimal("0.000005")


def number(value):
    if value is None or str(value).strip() in {"", "nan", "None"}:
        return Decimal(0)
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("Invalid distribution component")
    return result


def terms(row):
    return (
        number(row.get("dividCashPsBeforeTax")),
        number(row.get("dividStocksPs")) + number(row.get("dividReserveToStockPs")),
    )


def same(a, b):
    return all(abs(x - y) <= TOL for x, y in zip(a, b))


def missing(value):
    return value is None or str(value).strip() in {"", "nan", "None"}


def compatible_partial(row, reference):
    """A blank BaoStock field is unknown, not a reported numerical zero.

    This only checks consistency; a partial row cannot establish complete terms.
    Explicit zero values keep their ordinary equality constraint.
    """
    if row.get("source_kind") != "baostock":
        return same(terms(row), reference)
    cash = row.get("dividCashPsBeforeTax")
    if not missing(cash) and abs(number(cash) - reference[0]) > TOL:
        return False
    fields = [row.get("dividStocksPs"), row.get("dividReserveToStockPs")]
    known_stock = sum((number(v) for v in fields if not missing(v)), Decimal(0))
    if any(missing(v) for v in fields):
        return known_stock <= reference[1] + TOL
    return abs(known_stock - reference[1]) <= TOL


def resolve_terms(rows, nominal):
    if any("重整" in str(r.get("leg_type", "")) for r in rows):
        raise ValueError("restructuring_requires_actual_original_holder_allocation")
    cninfo = [r for r in rows if r.get("source_kind") == "cninfo"]
    legs = {}
    for row in cninfo:
        key = row["leg_id"]
        value = terms(row)
        if key in legs and not same(value, legs[key]):
            raise ValueError("same_distribution_leg_has_conflicting_revisions")
        legs[key] = value
    bulk = [
        (
            number(r["PRETAX_BONUS_RMB"]) / 10,
            (number(r["BONUS_RATIO"]) + number(r["IT_RATIO"])) / 10,
        )
        for r in nominal
    ]
    if len(legs) <= 1:
        complete = [
            r
            for r in rows
            if r.get("source_kind") != "baostock"
            or all(
                not missing(r.get(k))
                for k in (
                    "dividCashPsBeforeTax",
                    "dividStocksPs",
                    "dividReserveToStockPs",
                )
            )
        ]
        if not legs and not complete:
            # Without an independent complete record we cannot turn blank cash
            # or stock fields into facts about actual shareholder entitlements.
            raise ValueError("complete_actual_terms_need_independent_evidence")
        reference = next(iter(legs.values())) if legs else terms(complete[0])
        if any(not compatible_partial(r, reference) for r in rows) or any(
            not same(v, reference) for v in bulk
        ):
            raise ValueError("actual_terms_source_conflict")
        return reference
    if len(legs) > 6:
        raise ValueError("too_many_distribution_legs_require_manual_review")
    components = list(legs.values())
    full = (1 << len(components)) - 1
    sums = {
        mask: tuple(
            sum(
                (components[i][j] for i in range(len(components)) if mask & (1 << i)),
                Decimal(0),
            )
            for j in (0, 1)
        )
        for mask in range(1, full + 1)
    }
    sources = {}
    for row in rows:
        if row.get("source_kind") != "cninfo":
            sources.setdefault(row.get("source_kind", row["source_path"]), []).append(
                terms(row)
            )
    if bulk:
        sources["eastmoney_bulk"] = bulk
    independently_complete = False
    for source, values in sources.items():
        # Identical selected metadata cannot prove two separate equal-sized
        # legs. Ambiguous cases require an issuer implementation notice.
        values = list(dict.fromkeys(values))
        coverage = {0}
        for value in values:
            matching = [mask for mask, total in sums.items() if same(value, total)]
            if not matching:
                raise ValueError("source_value_not_a_verified_distribution_component")
            coverage = {old | mask for old in coverage for mask in matching}
        independently_complete |= full in coverage
    if not independently_complete:
        raise ValueError("multi_leg_total_needs_independent_complete_evidence")
    return sums[full]
