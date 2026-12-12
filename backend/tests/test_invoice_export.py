from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import UTC, datetime

from ocr_pipeline.invoices.export import InvoiceExport, to_csv_files, to_json, to_zip

WHEN = datetime(2026, 12, 13, 9, 30, tzinfo=UTC)


def record(job_id="a" * 32, **data):
    base = {
        "invoice_number": "INV-7",
        "invoice_date": "2026-11-12",
        "due_date": "2026-12-12",
        "currency": "EUR",
        "seller": {"name": "Steel Co (as printed)", "address": "1 Mill Rd", "tax_id": "GB123"},
        "buyer": {"name": "BLN Plant", "address": None, "tax_id": None},
        "line_items": [
            {"description": "Bolts, M8", "quantity": 3, "unit_price": 0.3333333, "amount": 1.0},
            {"description": "Plates", "quantity": 2.5, "unit_price": 199.5, "amount": 498.75},
        ],
        "subtotal": 499.75,
        "tax_total": 99.95,
        "total": 599.7,
        "payment_terms": "Net 30",
    }
    return InvoiceExport(job_id, "steel.pdf", base | data, 4, "Steel Co", "GB 123", WHEN, None)


def read(content: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline="")))


def test_invoices_csv_has_a_row_per_invoice_with_the_matched_vendor():
    (row,) = read(to_csv_files([record()])["invoices.csv"])
    assert row["invoice_id"] == "a" * 32 and row["file"] == "steel.pdf"
    assert row["vendor_id"] == "4" and row["vendor_name"] == "Steel Co" and row["vendor_tax_id"] == "GB 123"
    assert row["seller_name"] == "Steel Co (as printed)"  # what the invoice said stays available
    assert row["buyer_name"] == "BLN Plant" and row["buyer_address"] == ""
    assert (row["invoice_number"], row["invoice_date"], row["due_date"]) == ("INV-7", "2026-11-12", "2026-12-12")
    assert (row["subtotal"], row["tax_total"], row["total"]) == ("499.75", "99.95", "599.70")  # money: 2 decimals
    assert row["approved_at"] == WHEN.isoformat() and row["approval_note"] == ""


def test_lines_csv_has_a_row_per_line_item_numbered_from_one():
    rows = read(to_csv_files([record(), record("b" * 32, invoice_number="INV-8", line_items=[])])["lines.csv"])
    assert [(r["invoice_id"][0], r["line"]) for r in rows] == [("a", "1"), ("a", "2")]  # no lines, no rows
    assert rows[0]["description"] == "Bolts, M8"  # a comma inside a cell is quoted
    assert (rows[0]["quantity"], rows[0]["unit_price"], rows[0]["amount"]) == ("3", "0.333333", "1.00")
    assert rows[1]["quantity"] == "2.5" and rows[1]["currency"] == "EUR" and rows[1]["vendor_name"] == "Steel Co"


def test_cells_that_could_run_as_formulas_are_marked_as_text_but_numbers_are_not():
    risky = record(invoice_number="=HYPERLINK(\"http://x\")", payment_terms="+1 555", total=-25.5)
    (row,) = read(to_csv_files([risky])["invoices.csv"])
    assert row["invoice_number"].startswith("'=HYPERLINK") and row["payment_terms"] == "'+1 555"
    assert row["total"] == "-25.50"  # a credit note's total is a number, not a formula
    (line,) = read(to_csv_files([record(line_items=[{"description": "@SUM(A1)", "amount": -5}])])["lines.csv"])
    assert line["description"] == "'@SUM(A1)" and line["amount"] == "-5.00"


def test_accents_survive_and_excel_can_read_the_file():
    raw = to_csv_files([record(seller={"name": "Müller & Söhne", "address": None, "tax_id": None})])["invoices.csv"]
    assert raw.startswith(b"\xef\xbb\xbf")  # a BOM
    assert read(raw)[0]["seller_name"] == "Müller & Söhne"


def test_missing_values_are_empty_cells_not_the_word_none():
    sparse = InvoiceExport("c" * 32, "x.pdf", {"invoice_number": "9"}, None, None, None, None, None)
    (row,) = read(to_csv_files([sparse])["invoices.csv"])
    assert row["vendor_id"] == "" and row["total"] == "" and row["approved_at"] == "" and "None" not in row.values()
    assert read(to_csv_files([sparse])["lines.csv"]) == []


def test_zip_holds_both_csv_files():
    with zipfile.ZipFile(io.BytesIO(to_zip([record()]))) as archive:
        assert archive.namelist() == ["invoices.csv", "lines.csv"]
        assert read(archive.read("lines.csv"))[0]["line"] == "1"


def test_json_export_carries_the_data_and_the_vendor():
    doc = json.loads(to_json([record()], 12, WHEN))
    assert doc["export_id"] == 12 and doc["created_at"] == WHEN.isoformat()
    (inv,) = doc["invoices"]
    assert inv["vendor"] == {"id": 4, "name": "Steel Co", "tax_id": "GB 123"}
    assert inv["data"]["total"] == 599.7 and inv["data"]["line_items"][1]["description"] == "Plates"
    assert inv["approval_note"] is None
