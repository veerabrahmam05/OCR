from __future__ import annotations

import pytest

from ocr_pipeline.invoices.duplicates import Entry, compare, normalize_invoice_number
from ocr_pipeline.invoices.vendors import (
    AUTO_MATCH,
    SUGGEST,
    name_similarity,
    normalize_name,
    normalize_tax_id,
)


@pytest.mark.parametrize(
    "raw, key",
    [
        ("GB 123-456 789", "GB123456789"),
        ("gb123456789", "GB123456789"),
        ("29ABCDE1234F1Z5", "29ABCDE1234F1Z5"),
        ("12", None),  # a stray number, not a registration
        ("", None),
        (None, None),
    ],
)
def test_tax_ids_compare_by_letters_and_digits(raw, key):
    assert normalize_tax_id(raw) == key


@pytest.mark.parametrize(
    "raw, key",
    [
        ("Steel Co", "steel"),
        ("STEEL CO. LTD", "steel"),
        ("The Steel Company", "steel"),
        ("Müller GmbH", "muller"),
        ("Smith & Sons Ltd.", "smith and sons"),
        ("Ltd", "ltd"),  # only a legal form: kept rather than emptied
        ("", ""),
        (None, ""),
    ],
)
def test_names_drop_legal_forms_accents_and_punctuation(raw, key):
    assert normalize_name(raw) == key


def test_name_similarity_bands():
    key = normalize_name
    assert name_similarity(key("Steel Co"), key("STEEL CO. LTD")) == 1.0
    assert name_similarity(key("Sons Smith"), key("Smith Sons")) == 1.0  # word order does not matter
    assert name_similarity("", key("Steel Co")) == 0.0
    near = name_similarity(key("Nordic Metals"), key("Nordic Metal Works"))
    assert SUGGEST <= near < AUTO_MATCH  # similar, but for a person to confirm
    assert name_similarity(key("Acme Corp"), key("Apex Corp")) < SUGGEST


@pytest.mark.parametrize(
    "raw, key",
    [
        ("INV-0042", "42"),
        ("inv 42", "42"),
        ("No. 0042", "42"),
        ("42", "42"),
        ("0000324622", "324622"),
        ("A/12", "A12"),
        ("NOV-23", "NOV23"),  # "NO" is a prefix only before a digit
        ("000", "0"),
        ("", None),
        (None, None),
    ],
)
def test_invoice_numbers_compare_without_prefix_punctuation_or_zeros(raw, key):
    assert normalize_invoice_number(raw) == key


def entry(number="42", date="2026-11-12", total=41000, currency="EUR"):
    return Entry(number, date, total, currency)


def test_same_vendor_and_number_is_an_exact_duplicate():
    m = compare(entry(), entry(), same_vendor=True)
    assert m is not None and m.level == "exact"
    # An unknown total on either side does not rule it out.
    assert compare(entry(total=None), entry(), same_vendor=True).level == "exact"


def test_same_number_but_another_total_is_only_possible():
    m = compare(entry(), entry(total=45000), same_vendor=True)
    assert m is not None and m.level == "possible"
    assert "410.00" in m.reason and "450.00" in m.reason


def test_same_total_and_date_with_another_number_is_likely():
    assert compare(entry(), entry(number="43"), same_vendor=True).level == "likely"
    assert compare(entry(number=None), entry(number="43"), same_vendor=True).level == "likely"
    # A different date or total makes it an ordinary other invoice.
    assert compare(entry(), entry(number="43", date="2026-12-12"), same_vendor=True) is None
    assert compare(entry(), entry(number="43", total=100), same_vendor=True) is None


def test_a_similar_vendor_only_gives_a_possible_duplicate_on_total_and_date():
    assert compare(entry(), entry(number="43"), same_vendor=False).level == "possible"
    assert compare(entry(), entry(), same_vendor=False).level == "possible"  # the number alone proves nothing
    assert compare(entry(), entry(number="43", date="2026-12-12"), same_vendor=False) is None


def test_other_currencies_are_never_duplicates():
    assert compare(entry(), entry(currency="USD"), same_vendor=True) is None
    assert compare(entry(currency=None), entry(), same_vendor=True).level == "exact"  # unknown is not different


def test_nothing_matches_when_the_values_are_unknown():
    blank = Entry(None, None, None, None)
    assert compare(blank, blank, same_vendor=True) is None
