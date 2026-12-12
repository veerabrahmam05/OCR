"""Turning approved invoices into files: CSV (headers and line items) or JSON.

Everything comes from the corrected data of invoices that are locked, so the same
export can be downloaded again and gives the same file. Nothing here touches the
database or the web layer.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime
from typing import Any

INVOICE_COLUMNS = [
    "invoice_id", "file", "vendor_id", "vendor_name", "vendor_tax_id", "seller_name", "seller_address",
    "buyer_name", "buyer_address", "buyer_tax_id", "invoice_number", "invoice_date", "due_date", "currency",
    "subtotal", "tax_total", "total", "payment_terms", "approved_at", "approval_note",
]  # fmt: skip
LINE_COLUMNS = [
    "invoice_id", "invoice_number", "vendor_name", "line", "description", "quantity", "unit_price", "amount",
    "currency",
]  # fmt: skip

# A spreadsheet runs a cell that starts with one of these as a formula.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class InvoiceExport:
    """One approved invoice, as it goes into a file."""

    job_id: str
    filename: str
    data: dict[str, Any]  # the corrected invoice data
    vendor_id: int | None
    vendor_name: str | None  # the matched vendor, as written once for every invoice from them
    vendor_tax_id: str | None
    approved_at: datetime | None
    note: str | None  # why approval went ahead despite problems


def to_csv_files(records: list[InvoiceExport]) -> dict[str, bytes]:
    """``invoices.csv`` (a row per invoice) and ``lines.csv`` (a row per line item)."""
    invoices, lines = [], []
    for r in records:
        d = r.data
        seller, buyer = _party(d.get("seller")), _party(d.get("buyer"))
        invoices.append(
            [
                r.job_id, r.filename, r.vendor_id, r.vendor_name, r.vendor_tax_id, seller["name"], seller["address"],
                buyer["name"], buyer["address"], buyer["tax_id"], d.get("invoice_number"), d.get("invoice_date"),
                d.get("due_date"), d.get("currency"), _money(d.get("subtotal")), _money(d.get("tax_total")),
                _money(d.get("total")), d.get("payment_terms"), r.approved_at.isoformat() if r.approved_at else None,
                r.note,
            ]
        )  # fmt: skip
        for n, line in enumerate(_lines(d), start=1):
            lines.append(
                [
                    r.job_id, d.get("invoice_number"), r.vendor_name, n, line.get("description"),
                    _number(line.get("quantity")), _number(line.get("unit_price")), _money(line.get("amount")),
                    d.get("currency"),
                ]
            )  # fmt: skip
    return {
        "invoices.csv": _csv(INVOICE_COLUMNS, invoices),
        "lines.csv": _csv(LINE_COLUMNS, lines),
    }


def to_zip(records: list[InvoiceExport]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in to_csv_files(records).items():
            # A fixed timestamp: the same export is the same file every time it is downloaded.
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


def to_json(records: list[InvoiceExport], export_id: int, created_at: datetime) -> bytes:
    document = {
        "export_id": export_id,
        "created_at": created_at.isoformat(),
        "invoices": [
            {
                "invoice_id": r.job_id,
                "file": r.filename,
                "vendor": {"id": r.vendor_id, "name": r.vendor_name, "tax_id": r.vendor_tax_id},
                "approved_at": r.approved_at.isoformat() if r.approved_at else None,
                "approval_note": r.note,
                "data": r.data,
            }
            for r in records
        ],
    }
    return json.dumps(document, indent=2, ensure_ascii=False).encode("utf-8")


# --- helpers ------------------------------------------------------------------------------


def _csv(columns: list[str], rows: list[list[Any]]) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(v) for v in row])
    return out.getvalue().encode("utf-8-sig")  # the BOM makes Excel read accents correctly


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, str) and value.startswith(_FORMULA_STARTS) and not _is_number(value):
        return "'" + value  # shown as text, not run as a formula
    return value


def _is_number(text: str) -> bool:
    """A plain number such as "-5.00" is no formula, so a credit note's amounts stay numbers."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def _party(value: Any) -> dict[str, Any]:
    party = value if isinstance(value, dict) else {}
    return {"name": party.get("name"), "address": party.get("address"), "tax_id": party.get("tax_id")}


def _lines(data: dict[str, Any]) -> list[dict[str, Any]]:
    lines = data.get("line_items")
    return [line for line in lines if isinstance(line, dict)] if isinstance(lines, list) else []


def _number(value: Any) -> str | None:
    """A plain decimal: no exponent, no trailing zeros."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _money(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return f"{value:.2f}"
