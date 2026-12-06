"""Conservative implementation-date checks; never infer payment from ex-date."""

from datetime import date
from decimal import Decimal
import re
import unicodedata


DATE = (r"((?:19|20)\d{2})\s*(?:年|[-/.])\s*(1[0-2]|0?[1-9])\s*(?:月|[-/.])"
        r"\s*(3[01]|[12]\d|0?[1-9])"
        r"(?:\s*日|(?=(?:19|20)\d{2}\s*(?:年|[-/.]))|(?=\D|$))")


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def date_tokens(text):
    return [date(*map(int, m.groups())).isoformat() for m in re.finditer(DATE, text)]


def labelled_date(text, label):
    """Require one unambiguous date immediately after a reviewed field label."""
    values = set()
    s = compact(text)
    for match in re.finditer(label + r"[为是:：()R+＋0123日]{0,12}" + DATE, s):
        values.add(date(*map(int, match.groups()[-3:])).isoformat())
    if len(values) != 1:
        raise ValueError("Missing or conflicting explicitly labelled date")
    return values.pop()


def shanghai_schedule(text):
    """Read reviewed four-date A-share rows, rejecting B-share or mixed tables."""
    s = compact(text)
    if not all(word in s for word in ("股权登记日", "上市日", "现金红利")):
        raise ValueError("Missing explicit table headings")
    rows = set()
    for line in unicodedata.normalize("NFKC", text).splitlines():
        if re.match(r"^\s*A\s*股\s", line):
            values = date_tokens(line)
            if len(values) == 4:
                rows.add(tuple(values))
    if len(rows) != 1:
        raise ValueError("Missing or conflicting four-date A-share schedule")
    record, ex, listing, pay = rows.pop()
    return dict(record_date=record, ex_date=ex, stock_listing_date=listing, pay_date=pay)


def shanghai_cash_schedule(text):
    """Three-date cash-only A-share table; no stock listing is fabricated."""
    s = compact(text)
    if not all(word in s for word in ("股权登记日", "现金红利发放日", "除权")):
        raise ValueError("Missing cash-only schedule headings")
    rows = set()
    for line in unicodedata.normalize("NFKC", text).splitlines():
        if re.match(r"^\s*A\s*股\s", line):
            values = date_tokens(line)
            if len(values) == 3:
                rows.add(tuple(values))
    if len(rows) != 1:
        raise ValueError("Missing or conflicting cash-only A-share schedule")
    record, ex, pay = rows.pop()
    return dict(record_date=record, ex_date=ex, pay_date=pay)


def consistent_event(existing, reviewed):
    """Aliases cannot create a second economic credit or erase a disagreement."""
    if existing["security_id"] != reviewed["security_id"]:
        raise ValueError("Different historical security identities")
    for name in ("record_date", "ex_date", "pay_date", "stock_listing_date", "stock_credit_date"):
        old, new = existing.get(name), reviewed.get(name)
        old = None if old is None or str(old) in {"None", "nan", "NaT", "<NA>"} else str(old)[:10]
        new = None if new is None or str(new) in {"None", "nan", "NaT", "<NA>"} else str(new)[:10]
        if old is not None and new is not None and old != new:
            raise ValueError("Conflicting distribution " + name)
    for name in ("cash_per_share", "stock_per_share"):
        if Decimal(str(existing[name])) != Decimal(str(reviewed[name])):
            raise ValueError("Conflicting actual shareholder " + name)
    return True
