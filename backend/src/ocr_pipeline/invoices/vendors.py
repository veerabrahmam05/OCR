"""Normalising vendor names and tax IDs, so one supplier written several ways matches itself."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# At or above this similarity two names are taken to be the same vendor.
AUTO_MATCH = 0.9
# Between this and AUTO_MATCH the vendor is only suggested, for the reviewer to confirm.
SUGGEST = 0.75

# Legal forms that say nothing about who the vendor is: "Steel Co", "STEEL CO. LTD" and
# "Steel Company" are the same name once these are gone.
_LEGAL_FORMS = {
    "ltd", "limited", "inc", "incorporated", "llc", "llp", "lp", "gmbh", "ag", "sa", "srl", "spa",
    "bv", "nv", "plc", "co", "company", "corp", "corporation", "pvt", "pty", "ltda", "oy", "sarl",
    "kg", "ohg", "the",
}  # fmt: skip

_MIN_TAX_ID = 5  # shorter than this is a stray number, not a registration


def normalize_tax_id(raw: str | None) -> str | None:
    """Letters and digits only, upper case: "GB 123-456 789" and "gb123456789" match."""
    if not raw:
        return None
    key = re.sub(r"[^0-9A-Z]", "", raw.upper())
    return key if len(key) >= _MIN_TAX_ID else None


def normalize_name(raw: str | None) -> str:
    """A comparison key: lower case, no accents or punctuation, no legal form ("Ltd", "GmbH")."""
    if not raw:
        return ""
    text = unicodedata.normalize("NFKD", raw)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower().replace("&", " and ")
    tokens = re.sub(r"[^0-9a-z]+", " ", text).split()
    meaningful = [t for t in tokens if t not in _LEGAL_FORMS]
    return " ".join(meaningful or tokens)  # a name that is only a legal form keeps it


def name_similarity(a: str, b: str) -> float:
    """0 to 1 for two keys from ``normalize_name``; word order does not matter."""
    if not a or not b:
        return 0.0
    if a == b or sorted(a.split()) == sorted(b.split()):
        return 1.0
    return SequenceMatcher(None, a, b).ratio()
