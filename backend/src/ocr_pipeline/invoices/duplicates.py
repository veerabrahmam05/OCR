"""Finding invoices that may be the same one twice.

Three levels, strongest first:

* ``exact``: same vendor and invoice number, and the same total (or one is unknown).
* ``likely``: same vendor, total and date, but another invoice number. Covers an invoice
  that was re-keyed, or whose number OCR misread.
* ``possible``: same vendor and number but a different total (often a corrected
  re-issue), or the same total and date from a vendor with a similar name.

Nothing here decides anything: it only says what looks alike, with a reason a
reviewer can check. Invoices in different currencies are never duplicates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Level = Literal["exact", "likely", "possible"]
LEVELS: tuple[Level, ...] = ("exact", "likely", "possible")

# "INV-0042", "inv 42", "No. 0042" and "42" are one number. The prefix goes only before
# a digit, so "NOV-23" is left alone.
_PREFIX = re.compile(r"^(INVOICE|INV|NO|NR)(?=\d)")


def normalize_invoice_number(raw: object) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    key = _PREFIX.sub("", re.sub(r"[^0-9A-Z]", "", str(raw).upper()))
    return (key.lstrip("0") or "0") if key else None


@dataclass(frozen=True)
class Entry:
    """What is compared about one invoice."""

    number: str | None  # normalised
    date: str | None  # ISO
    total_cents: int | None
    currency: str | None


@dataclass(frozen=True)
class Match:
    level: Level
    reason: str


def compare(a: Entry, b: Entry, same_vendor: bool) -> Match | None:
    """How ``a`` and ``b`` look alike, or None. ``same_vendor`` False means only a similar name."""
    if a.currency and b.currency and a.currency != b.currency:
        return None
    same_total = a.total_cents is not None and a.total_cents == b.total_cents
    totals_clash = a.total_cents is not None and b.total_cents is not None and not same_total
    same_number = a.number is not None and a.number == b.number
    same_date = a.date is not None and a.date == b.date

    if same_vendor:
        if same_number and not totals_clash:
            return Match("exact", "Same vendor and invoice number" + (" and total." if same_total else "."))
        if same_number:
            return Match(
                "possible",
                f"Same vendor and invoice number, but the total differs ({_money(a.total_cents)} here, "
                f"{_money(b.total_cents)} there): a corrected re-issue?",
            )
        if same_total and same_date:
            return Match("likely", "Same vendor, total and invoice date, but a different invoice number.")
    elif same_total and same_date:
        return Match("possible", "Same total and invoice date, from a vendor with a similar name.")
    return None


def _money(cents: int | None) -> str:
    return "unknown" if cents is None else f"{cents / 100:,.2f}"
