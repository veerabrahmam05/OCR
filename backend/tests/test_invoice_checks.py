from __future__ import annotations

import copy

import pytest

from ocr_pipeline.invoices import check_invoice

GOOD = {
    "invoice_number": "INV-7",
    "invoice_date": "2026-11-12",
    "due_date": "2026-12-12",
    "currency": "EUR",
    "seller": {"name": "Steel Co", "address": None, "tax_id": None},
    "buyer": None,
    "line_items": [
        {"description": "Bolts", "quantity": 3, "unit_price": 0.333, "amount": 1.0},  # 0.999 rounds to 1.00
        {"description": "Plates", "quantity": 2, "unit_price": 199.5, "amount": 399.0},
    ],
    "subtotal": 400.0,
    "tax_total": 76.0,
    "total": 476.0,
    "payment_terms": None,
}


def checks(data):
    return {c.code: c for c in check_invoice(data)}


def changed(**changes):
    data = copy.deepcopy(GOOD)
    for path, value in changes.items():
        node = data
        *parents, last = path.split("__")
        for key in parents:
            node = node[int(key)] if key.isdigit() else node[key]
        node[int(last) if last.isdigit() else last] = value
    return data


def test_a_consistent_invoice_passes_everything():
    assert {code: c.status for code, c in checks(GOOD).items()} == {
        "required": "passed",
        "line_amounts": "passed",
        "lines_sum": "passed",
        "total_sum": "passed",
        "due_date": "passed",
        "currency": "passed",
    }


def test_missing_required_fields_are_named():
    data = changed(invoice_number=None, total=None)
    data["seller"] = None
    c = checks(data)["required"]
    assert c.status == "failed" and c.severity == "error"
    assert [p.fields for p in c.problems] == [["invoice_number"], ["seller.name"], ["total"]]


def test_wrong_line_amount_points_at_that_line():
    c = checks(changed(line_items__1__amount=390.0))["line_amounts"]
    assert c.status == "failed"
    (problem,) = c.problems
    assert problem.fields == ["line_items[1].quantity", "line_items[1].unit_price", "line_items[1].amount"]
    assert problem.message == "Line 2: 2 × 199.5 = 399.00, but the amount is 390.00."


def test_lines_must_add_up_to_the_subtotal():
    c = checks(changed(subtotal=410.0))["lines_sum"]
    assert c.status == "failed"
    assert c.problems[0].fields == ["line_items[0].amount", "line_items[1].amount", "subtotal"]
    assert "add up to 400.00, but the subtotal is 410.00" in c.problems[0].message


def test_without_subtotal_or_tax_the_lines_make_up_the_total():
    data = changed(subtotal=None, tax_total=None, total=400.0)
    assert checks(data)["lines_sum"].status == "passed"
    data = changed(subtotal=None, tax_total=None, total=450.0)
    assert checks(data)["lines_sum"].problems[0].fields[-1] == "total"
    # With tax but no subtotal there is nothing to compare the lines with.
    assert checks(changed(subtotal=None))["lines_sum"].status == "skipped"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"total": 480.0}, "400.00 + 76.00 tax = 476.00, but the total is 480.00."),
        ({"tax_total": None}, "The subtotal is 400.00 and the total 476.00, and no tax was found."),
    ],
)
def test_subtotal_plus_tax_must_equal_the_total(changes, message):
    c = checks(changed(**changes))["total_sum"]
    assert c.status == "failed" and c.problems[0].message == message
    assert c.problems[0].fields == ["subtotal", "tax_total", "total"]


def test_due_date_before_the_invoice_date_is_a_warning():
    c = checks(changed(due_date="2026-11-01"))["due_date"]
    assert c.status == "failed" and c.severity == "warning"
    assert c.problems[0].fields == ["invoice_date", "due_date"]


@pytest.mark.parametrize("currency", [None, "", "usd", "Dollars"])
def test_currency_must_be_a_code(currency):
    assert checks(changed(currency=currency))["currency"].status == "failed"


def test_checks_without_the_values_they_need_are_skipped():
    c = checks({"invoice_number": "X", "line_items": []})
    assert {code: c.status for code, c in c.items() if c.status == "skipped"} == {
        "line_amounts": "skipped",
        "lines_sum": "skipped",
        "total_sum": "skipped",
        "due_date": "skipped",
    }
    assert c["lines_sum"].note == "The invoice has no line items."


def test_lines_without_amounts_skip_the_sum():
    c = checks(changed(line_items__0__amount=None))
    assert c["lines_sum"].status == "skipped" and c["line_amounts"].status == "passed"  # line 2 still checked
