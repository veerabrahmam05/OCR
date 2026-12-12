from __future__ import annotations

from ocr_pipeline.api.store import JobStore
from ocr_pipeline.invoices import check_invoice
from ocr_pipeline.invoices.registry import Duplicate, InvoiceRegistry
from ocr_pipeline.invoices.review import find_blockers

GOOD = {
    "invoice_number": "INV-7",
    "invoice_date": "2026-11-12",
    "currency": "EUR",
    "seller": {"name": "Steel Co"},
    "line_items": [{"description": "Bolts", "quantity": 2, "unit_price": 5, "amount": 10}],
    "subtotal": 10,
    "tax_total": 2,
    "total": 12,
}


def duplicate(level="exact", dismissed=False, filename="other.pdf"):
    return Duplicate("a" * 32, filename, level, "Same vendor and invoice number.", dismissed, "7", None, 12.0, "EUR")


def test_a_clean_invoice_has_no_blockers():
    assert find_blockers(check_invoice(GOOD), []) == []


def test_failed_error_checks_block_with_the_fields_to_look_at():
    data = GOOD | {"total": 99}  # subtotal + tax is 12
    (blocker,) = find_blockers(check_invoice(data), [])
    assert blocker.kind == "check" and blocker.fields == ["subtotal", "tax_total", "total"]
    assert blocker.message.startswith("Subtotal + tax = total: ")


def test_warnings_and_skipped_checks_do_not_block():
    data = GOOD | {"currency": None, "due_date": "2026-01-01"}  # a currency warning and a due date warning
    assert [c.status for c in check_invoice(data) if c.severity == "warning"] == ["failed", "failed"]
    assert find_blockers(check_invoice(data), []) == []


def test_only_undismissed_exact_duplicates_block():
    checks = check_invoice(GOOD)
    (blocker,) = find_blockers(checks, [duplicate(filename="first.pdf")])
    assert blocker.kind == "duplicate" and blocker.message.startswith("Duplicate of first.pdf: ")
    assert find_blockers(checks, [duplicate(dismissed=True), duplicate("likely"), duplicate("possible")]) == []


def test_a_database_from_before_the_review_columns_is_upgraded(tmp_path):
    store = JobStore(tmp_path)
    store.add_tables(
        """CREATE TABLE invoice_index (
            job_id TEXT PRIMARY KEY, vendor_id INTEGER, vendor_confirmed INTEGER NOT NULL DEFAULT 0,
            suggested_vendor_id INTEGER, seller_name TEXT, seller_tax_id TEXT, number_raw TEXT, number_key TEXT,
            invoice_date TEXT, total_cents INTEGER, currency TEXT, updated_at TEXT NOT NULL);
        INSERT INTO invoice_index (job_id, updated_at) VALUES ('old', 'x');"""
    )
    registry = InvoiceRegistry(store)
    with store.transaction() as db:
        columns = {r["name"] for r in db.execute("PRAGMA table_info(invoice_index)")}
    assert {"due_date", "check_errors", "check_warnings"} <= columns
    assert not registry.indexed("old")  # the old row lacks the check counts, so it is indexed again
    InvoiceRegistry(store)  # a second start changes nothing
    store.close()
