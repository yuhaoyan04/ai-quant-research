"""Paper order planning from actual inventory and a pre-order market snapshot."""

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal
from hashlib import sha256
import json
from numbers import Integral
from pathlib import Path
from typing import Mapping

import pandas as pd

from .governance import AdmissionError, assert_basket, assert_decision_inputs, utc


@dataclass(frozen=True)
class Position:
    shares: int
    sellable: int


@dataclass(frozen=True)
class Quote:
    price_fen: int
    first_seen_at: str
    buy_lot: int
    sell_lot: int
    max_order_shares: int
    can_buy: bool
    can_sell: bool


@dataclass(frozen=True)
class OrderPlan:
    security_id: str
    requested_shares: int
    planned_shares: int
    reserved_fen: int
    limits: tuple[str, ...]


def integer_values(*values) -> bool:
    return all(isinstance(n, Integral) and not isinstance(n, bool) for n in values)


def plan_orders(weights: Mapping[str, float], holdings: Mapping[str, Position], quotes: Mapping[str, Quote],
                *, nav_fen: int, cash_fen: int, cutoff, fee_bp: int) -> list[OrderPlan]:
    """Use no unfilled sale proceeds and retain every nonzero inventory position."""
    decision = utc(cutoff)
    weights = {code: Decimal(str(weight)) for code, weight in weights.items()}
    if (not integer_values(nav_fen, cash_fen, fee_bp) or nav_fen <= 0 or cash_fen < 0 or cash_fen > nav_fen or fee_bp < 0
            or any(not w.is_finite() or w < 0 for w in weights.values())
            or sum(weights.values()) > 1 + Decimal("1e-9")):
        raise AdmissionError("Invalid portfolio budget, costs or target weights")

    orders = []
    for code in sorted(set(weights) | set(holdings)):
        position = holdings.get(code, Position(0, 0))
        quote = quotes.get(code)
        if (not code.strip() or quote is None
                or not integer_values(position.shares, position.sellable, quote.price_fen, quote.buy_lot,
                                      quote.sell_lot, quote.max_order_shares)
                or not isinstance(quote.can_buy, bool) or not isinstance(quote.can_sell, bool)
                or position.shares < 0 or not 0 <= position.sellable <= position.shares
                or quote.price_fen <= 0 or min(quote.buy_lot, quote.sell_lot) <= 0
                or quote.max_order_shares < 0 or utc(quote.first_seen_at) >= decision):
            raise AdmissionError(f"Incomplete or invalid pre-order inventory or market data for {code}")
        target = int(weights.get(code, 0) * nav_fen / quote.price_fen)
        desired = target - position.shares
        if not desired:
            continue
        buy = desired > 0
        if not (quote.can_buy if buy else quote.can_sell):
            orders.append(OrderPlan(code, desired, 0, 0, ("side_blocked",)))
            continue

        limits = []
        qty = abs(desired)
        if not buy and qty > position.sellable:
            qty = position.sellable
            limits.append("sellable_inventory")
        if qty > quote.max_order_shares:
            qty = quote.max_order_shares
            limits.append("participation")
        lot = quote.buy_lot if buy else quote.sell_lot
        rounded = qty // lot * lot
        if qty != rounded:
            limits.append("lot_rounding")
        qty = rounded
        reserved = 0
        if buy:
            available = cash_fen * 10_000 // (quote.price_fen * (10_000 + fee_bp))
            if available < qty:
                qty = available // lot * lot
                limits.append("confirmed_cash")
            reserved = (qty * quote.price_fen * (10_000 + fee_bp) + 9_999) // 10_000
            cash_fen -= reserved
        orders.append(OrderPlan(code, desired, qty if buy else -qty, reserved, tuple(limits)))
    return orders


def admit_bundle(bundle: dict, evidence_dir: Path) -> list[OrderPlan]:
    """Validate evidence before converting any target allocation into paper orders."""
    evidence = pd.DataFrame(bundle["evidence"])
    assert_decision_inputs(evidence, bundle["order_at"], bundle["cutoff"])
    if "source_file" not in evidence:
        raise AdmissionError("The input evidence must identify archived files")
    evidence_dir = evidence_dir.resolve()
    inputs = {}
    for row in evidence.itertuples(index=False):
        source = (evidence_dir / str(row.source_file)).resolve()
        if not source.is_relative_to(evidence_dir) or not source.is_file():
            raise AdmissionError(f"Missing archived evidence for {row.kind}")
        payload = source.read_bytes()
        if sha256(payload).hexdigest() != row.source_sha256:
            raise AdmissionError(f"Archived evidence checksum mismatch for {row.kind}")
        if row.kind in {"weights", "membership", "liquidity"}:
            inputs[row.kind] = json.loads(payload)
    weights = pd.DataFrame(inputs["weights"])
    assert_basket(weights, pd.Series(inputs["membership"], dtype=str))
    holdings = {sid: Position(**row) for sid, row in bundle["holdings"].items()}
    quotes = {sid: Quote(**row) for sid, row in inputs["liquidity"].items()}
    snapshot_received = utc(evidence.loc[evidence.kind.eq("liquidity"), "first_seen_at"].item())
    if any(utc(quote.first_seen_at) > snapshot_received for quote in quotes.values()):
        raise AdmissionError("A quote arrived after the liquidity snapshot was recorded")
    foreign = set(bundle["target_weights"]).difference(weights["security_id"])
    if foreign:
        raise AdmissionError("This order adapter accepts only targets in the admitted index membership")
    return plan_orders(bundle["target_weights"], holdings, quotes, nav_fen=bundle["nav_fen"],
                       cash_fen=bundle["cash_fen"], cutoff=bundle["cutoff"], fee_bp=bundle["fee_bp"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.bundle.read_bytes()
    orders = admit_bundle(json.loads(payload), args.evidence_dir)
    report = {"scope": "paper_order_plan", "input_sha256": sha256(payload).hexdigest(),
              "orders": [asdict(order) for order in orders]}
    with args.output.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
