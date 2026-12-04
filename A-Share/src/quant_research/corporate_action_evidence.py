"""Corroborate a published reference using dated terms, never opening gaps.

The effective-date interval spans the previous observed close through resumption.
Providers are evaluated separately to avoid applying the same action twice.
Conflicting overlapping terms are rejected; complementary rows may be combined.
"""

from collections import defaultdict
import numpy as np
import pandas as pd


def _schedules(primary, supplemental):
    rows = defaultdict(list)
    for row in primary.itertuples(index=False):
        date = pd.to_datetime(row.trade_date)
        notice = pd.to_datetime(row.dividPlanDate, errors="coerce")
        if pd.isna(notice) or notice >= date:
            continue
        rows[(row.instrument_id, "primary")].append(
            (
                date,
                notice,
                float(row.dividCashPsBeforeTax),
                float(row.dividStocksPs),
                float(row.dividReserveToStockPs),
                0.0,
                0.0,
            )
        )
    for row in supplemental.itertuples(index=False):
        date = pd.Timestamp(row.effective_date)
        notice = pd.Timestamp(row.notice_date)
        if date >= pd.Timestamp("2025-01-01") or notice >= date:
            continue
        rows[(row.instrument_id, row.source)].append(
            (
                date,
                notice,
                row.cash,
                row.bonus,
                row.reserve,
                row.rights,
                row.rights_price,
            )
        )
    output = defaultdict(dict)
    for (code, source), values in rows.items():
        groups = defaultdict(list)
        for v in values:
            groups[v[0]].append(v)
        merged = []
        for date, items in sorted(groups.items()):
            items = sorted(set(items))
            fields = np.array([i[2:] for i in items], dtype=float)
            # Different reports of the same nonzero component are ambiguous.
            # A cash-only and a transfer-only record are complementary, not two
            # separate applications of the same date's denominator.
            nonzero = fields != 0
            if np.any(nonzero[:, :4].sum(axis=0) > 1):
                # Identical terms from two notices are a duplicate, not a sum.
                unique = np.unique(fields, axis=0)
                if len(unique) != 1:
                    merged.append((date, None))
                    continue
                total = unique[0]
            else:
                total = fields.sum(axis=0)
            if not np.isfinite(total).all() or (total < 0).any():
                merged.append((date, None))
                continue
            merged.append((date, total))
        output[code][source] = merged
    return output


def corroborate_connections(
    connections, primary, supplemental, tolerance, *, return_proof=False
):
    schedules = _schedules(primary, supplemental)
    accepted = np.zeros(len(connections), dtype=bool)
    proofs = []
    for index, row in enumerate(connections.itertuples(index=False)):
        previous_date = pd.to_datetime(row.previous_date)
        day = pd.Timestamp(row.trade_date)
        if (
            pd.isna(previous_date)
            or not np.isfinite(row.previous_close)
            or row.previous_close <= 0
            or abs(row.reference_ratio - 1) < 1e-10
        ):
            continue
        for source, events in schedules.get(row.instrument_id, {}).items():
            relevant = [
                (date, terms) for date, terms in events if previous_date < date <= day
            ]
            if not relevant or any(terms is None for _, terms in relevant):
                continue
            price = float(row.previous_close)
            effective = []
            for date, (cash, bonus, reserve, rights, subscription) in relevant:
                price = (price - cash + rights * subscription) / (
                    1 + bonus + reserve + rights
                )
                effective.append(str(date.date()))
            if price > 0 and abs(price - row.pre_close) <= tolerance[index]:
                accepted[index] = True
                proofs.append(
                    dict(
                        instrument_id=row.instrument_id,
                        trade_date=str(day.date()),
                        previous_date=str(previous_date.date()),
                        source=source,
                        effective_dates=",".join(effective),
                        expected_reference=price,
                        published_reference=row.pre_close,
                        difference=row.pre_close - price,
                    )
                )
                break
    return (accepted, pd.DataFrame(proofs)) if return_proof else accepted
