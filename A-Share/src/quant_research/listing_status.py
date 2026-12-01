"""Apply exchange listing notices using the information known before each order day."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path
import csv

from quant_research.intraday_backtest import AccountMark, ZERO, money


DELISTED_VALUATIONS = ("carry_last", "zero")


@dataclass(frozen=True)
class ListingNotice:
    security_id: str
    published_on: date
    source_url: str
    closed_on: date | None = None


@dataclass(frozen=True)
class ListingRestrictions:
    no_buy: frozenset[str] = frozenset()
    closed: frozenset[str] = frozenset()


def restrictions_at(notices: tuple[ListingNotice, ...], day: date) -> ListingRestrictions:
    # Date-only releases become usable on the following trading day. Earlier-dated
    # notices can set a scheduled closure, but availability is never backdated.
    visible = [notice for notice in notices if notice.published_on < day]
    return ListingRestrictions(frozenset(n.security_id for n in visible),
                               frozenset(n.security_id for n in visible if n.closed_on is not None and n.closed_on <= day))


def mark_delisted_positions(mark: AccountMark, positions: Mapping[str, int], prices: Mapping[str, Decimal],
                            restrictions: ListingRestrictions, policy: str) -> tuple[AccountMark, Decimal]:
    """Value confirmed closures without selling their inventory or crediting cash."""
    if policy not in DELISTED_VALUATIONS:
        raise ValueError(f"Unknown delisted valuation policy: {policy}")
    last_value = money(sum((positions[sid] * prices[sid] for sid in positions.keys() & restrictions.closed), ZERO))
    if policy == "zero" and last_value:
        mark = replace(mark, nav=mark.nav - last_value, market_value=mark.market_value - last_value)
    return mark, last_value


def read_listing_notices(path: Path | None, last_day: date) -> tuple[ListingNotice, ...]:
    if path is None:
        return ()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = tuple(ListingNotice(r["security_id"], date.fromisoformat(r["published_on"]), r["source_url"],
                                   date.fromisoformat(r["closed_on"]) if r["closed_on"] else None)
                     for r in csv.DictReader(stream))
    if any(n.published_on > last_day or n.closed_on is not None and n.closed_on > last_day
           or not n.security_id.startswith(("sh.", "sz.", "bj.")) or not n.source_url.startswith("https://") for n in rows):
        raise ValueError("Expected historical A-share listing events with preserved source links")
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate listing notices")
    return rows
