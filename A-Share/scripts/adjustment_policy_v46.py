"""Evidence gate for a future data revision; deliberately excludes opening prices.

The historical v24/v44 chains remain immutable. A blocked link must be repaired
or start a new segment; it must never silently smooth an unexplained price gap.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AdjustmentDecision:
    multiplier: float | None
    status: str


def adjustment_step(
    previous_close,
    reference,
    *,
    previous_trade_unresolved=False,
    announced_reference=None,
    vendor_before=None,
    vendor_after=None,
    price_tolerance=0.010001
):
    if not all(math.isfinite(v) and v > 0 for v in [previous_close, reference]):
        return AdjustmentDecision(None, "invalid_price")
    if previous_trade_unresolved:
        return AdjustmentDecision(None, "unresolved_trade_status")
    ratio = reference / previous_close
    vendor_ok = all(
        v is not None and math.isfinite(v) and v > 0
        for v in [vendor_before, vendor_after]
    )
    vendor_ratio = vendor_before / vendor_after if vendor_ok else None
    vendor_event = vendor_ok and not math.isclose(
        vendor_ratio, 1.0, rel_tol=0, abs_tol=1e-10
    )
    if announced_reference is not None:
        if not math.isfinite(announced_reference) or announced_reference <= 0:
            return AdjustmentDecision(None, "invalid_announcement_reference")
        if abs(reference - announced_reference) > price_tolerance:
            return AdjustmentDecision(None, "announcement_disagrees")
        return AdjustmentDecision(ratio, "announcement_verified")
    if math.isclose(ratio, 1.0, rel_tol=0, abs_tol=1e-10):
        return (
            AdjustmentDecision(None, "vendor_reference_conflict")
            if vendor_event
            else AdjustmentDecision(1.0, "ordinary_day")
        )
    if (
        vendor_event
        and abs(reference - previous_close * vendor_ratio) <= price_tolerance
    ):
        return AdjustmentDecision(ratio, "vendor_corroborated_not_independent")
    return AdjustmentDecision(None, "unconfirmed_reference_change")
