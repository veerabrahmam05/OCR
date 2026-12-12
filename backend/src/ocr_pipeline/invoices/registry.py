"""Vendors and the invoice index, kept in the jobs database.

Every finished invoice job has one row in ``invoice_index`` with the values worth
comparing (vendor, normalised number, date, total, currency). The row is rebuilt
whenever the job's data changes, so a correction moves an invoice to another vendor
or in or out of a duplicate group at once. Vendors are found from the invoices
themselves: by tax ID, else by a similar name. A reviewer's choice of vendor sticks.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ocr_pipeline.api.store import JobStore
from ocr_pipeline.invoices.duplicates import (
    LEVELS,
    Entry,
    Level,
    compare,
    normalize_invoice_number,
)
from ocr_pipeline.invoices.vendors import (
    AUTO_MATCH,
    SUGGEST,
    name_similarity,
    normalize_name,
    normalize_tax_id,
)

_TABLES = """
CREATE TABLE IF NOT EXISTS vendors (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    name_key   TEXT NOT NULL,
    tax_id     TEXT,
    tax_key    TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS vendors_tax ON vendors(tax_key);
CREATE TABLE IF NOT EXISTS invoice_index (
    job_id              TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    vendor_id           INTEGER REFERENCES vendors(id) ON DELETE SET NULL,
    vendor_confirmed    INTEGER NOT NULL DEFAULT 0,
    suggested_vendor_id INTEGER REFERENCES vendors(id) ON DELETE SET NULL,
    seller_name         TEXT,
    seller_tax_id       TEXT,
    number_raw          TEXT,
    number_key          TEXT,
    invoice_date        TEXT,
    total_cents         INTEGER,
    currency            TEXT,
    updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS invoice_index_vendor ON invoice_index(vendor_id);
CREATE TABLE IF NOT EXISTS duplicate_dismissals (
    job_a      TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    job_b      TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (job_a, job_b)
);
"""


@dataclass(frozen=True)
class Vendor:
    id: int
    name: str
    tax_id: str | None


@dataclass(frozen=True)
class VendorLink:
    vendor: Vendor | None
    confirmed: bool  # a reviewer chose or confirmed it
    suggestion: Vendor | None  # a similar vendor that was not matched automatically


@dataclass(frozen=True)
class Duplicate:
    job_id: str
    filename: str
    level: Level
    reason: str
    dismissed: bool
    invoice_number: str | None
    invoice_date: str | None
    total: float | None
    currency: str | None


@dataclass(frozen=True)
class VendorSummary:
    vendor: Vendor
    invoice_count: int


@dataclass(frozen=True)
class VendorInvoice:
    job_id: str
    filename: str
    invoice_number: str | None
    invoice_date: str | None
    total: float | None
    currency: str | None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _cents(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return round(value * 100)


def _vendor(row: sqlite3.Row | None) -> Vendor | None:
    return Vendor(row["id"], row["name"], row["tax_id"]) if row is not None else None


class InvoiceRegistry:
    def __init__(self, store: JobStore):
        self.store = store
        store.add_tables(_TABLES)

    # --- keeping the index up to date ------------------------------------------------

    def indexed(self, job_id: str) -> bool:
        with self.store.transaction() as db:
            return db.execute("SELECT 1 FROM invoice_index WHERE job_id = ?", (job_id,)).fetchone() is not None

    def reindex(self, job_id: str, data: dict[str, Any]) -> None:
        """Record the invoice's current (corrected) data and find its vendor."""
        seller = data.get("seller") if isinstance(data.get("seller"), dict) else {}
        name, tax_id = _text(seller.get("name")), _text(seller.get("tax_id"))
        number = _text(data.get("invoice_number"))
        date = _text(data.get("invoice_date"))
        currency = _text(data.get("currency"))
        with self.store.transaction() as db:
            row = db.execute(
                "SELECT vendor_id, vendor_confirmed FROM invoice_index WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is not None and row["vendor_confirmed"]:
                vendor_id, suggested, confirmed = row["vendor_id"], None, 1  # the reviewer's choice stays
            else:
                vendor_id, suggested = self._find_vendor(db, name, tax_id)
                confirmed = 0
            db.execute(
                """INSERT INTO invoice_index (job_id, vendor_id, vendor_confirmed, suggested_vendor_id,
                       seller_name, seller_tax_id, number_raw, number_key, invoice_date, total_cents,
                       currency, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(job_id) DO UPDATE SET vendor_id=excluded.vendor_id,
                       vendor_confirmed=excluded.vendor_confirmed,
                       suggested_vendor_id=excluded.suggested_vendor_id,
                       seller_name=excluded.seller_name, seller_tax_id=excluded.seller_tax_id,
                       number_raw=excluded.number_raw, number_key=excluded.number_key,
                       invoice_date=excluded.invoice_date, total_cents=excluded.total_cents,
                       currency=excluded.currency, updated_at=excluded.updated_at""",
                (
                    job_id, vendor_id, confirmed, suggested, name, tax_id, number,
                    normalize_invoice_number(number), date, _cents(data.get("total")),
                    currency.upper() if currency else None, _now(),
                ),
            )  # fmt: skip
            self._drop_unused_vendors(db)

    def forget(self, job_id: str) -> None:
        """After a job is deleted (its rows go with it): drop vendors nothing refers to now."""
        with self.store.transaction() as db:
            self._drop_unused_vendors(db)

    @staticmethod
    def _drop_unused_vendors(db: sqlite3.Connection) -> None:
        db.execute("DELETE FROM vendors WHERE id NOT IN (SELECT vendor_id FROM invoice_index WHERE vendor_id IS NOT NULL)")

    def _find_vendor(self, db: sqlite3.Connection, name: str | None, tax_id: str | None) -> tuple[int | None, int | None]:
        """(vendor to use, similar vendor to suggest). Creates the vendor if none matches."""
        tax_key, name_key = normalize_tax_id(tax_id), normalize_name(name)
        if not tax_key and not name_key:
            return None, None
        if tax_key:
            found = db.execute("SELECT id FROM vendors WHERE tax_key = ?", (tax_key,)).fetchone()
            if found:
                return found["id"], None

        best, best_score = None, 0.0
        for v in db.execute("SELECT id, name_key, tax_key FROM vendors"):
            if tax_key and v["tax_key"]:  # both registered, and not the same registration
                continue
            score = name_similarity(name_key, v["name_key"])
            if score > best_score:
                best, best_score = v, score
        if best is not None and best_score >= AUTO_MATCH:
            if tax_key and not best["tax_key"]:  # first time this vendor's tax ID is seen
                db.execute("UPDATE vendors SET tax_id = ?, tax_key = ? WHERE id = ?", (tax_id, tax_key, best["id"]))
            return best["id"], None
        suggestion = best["id"] if best is not None and best_score >= SUGGEST else None
        return self._new_vendor(db, name or tax_id or "", tax_id), suggestion

    @staticmethod
    def _new_vendor(db: sqlite3.Connection, name: str, tax_id: str | None) -> int:
        cur = db.execute(
            "INSERT INTO vendors (name, name_key, tax_id, tax_key, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, normalize_name(name), tax_id, normalize_tax_id(tax_id), _now()),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    # --- vendors ---------------------------------------------------------------------

    def link(self, job_id: str) -> VendorLink | None:
        """The invoice's vendor, or None if the job is not in the index."""
        with self.store.transaction() as db:
            row = db.execute(
                "SELECT vendor_id, vendor_confirmed, suggested_vendor_id FROM invoice_index WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            return VendorLink(
                self._get_vendor(db, row["vendor_id"]),
                bool(row["vendor_confirmed"]),
                self._get_vendor(db, row["suggested_vendor_id"]),
            )

    @staticmethod
    def _get_vendor(db: sqlite3.Connection, vendor_id: int | None) -> Vendor | None:
        if vendor_id is None:
            return None
        return _vendor(db.execute("SELECT id, name, tax_id FROM vendors WHERE id = ?", (vendor_id,)).fetchone())

    def set_vendor(self, job_id: str, vendor_id: int | None = None, name: str | None = None) -> None:
        """The reviewer's choice: an existing vendor, or a new one with ``name``. It sticks.

        Raises LookupError if the job is not indexed or the vendor does not exist,
        ValueError unless exactly one of ``vendor_id`` and ``name`` is given.
        """
        if (vendor_id is None) == (name is None or not name.strip()):
            raise ValueError("give a vendor_id or a name, not both")
        with self.store.transaction() as db:
            row = db.execute("SELECT seller_tax_id FROM invoice_index WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise LookupError("the invoice has no data to attach a vendor to")
            if vendor_id is not None:
                if self._get_vendor(db, vendor_id) is None:
                    raise LookupError(f"vendor {vendor_id} not found")
            else:
                tax_id = row["seller_tax_id"]
                taken = tax_id and db.execute(
                    "SELECT 1 FROM vendors WHERE tax_key = ?", (normalize_tax_id(tax_id),)
                ).fetchone()
                vendor_id = self._new_vendor(db, (name or "").strip(), None if taken else tax_id)
            db.execute(
                "UPDATE invoice_index SET vendor_id = ?, vendor_confirmed = 1, suggested_vendor_id = NULL WHERE job_id = ?",
                (vendor_id, job_id),
            )
            self._drop_unused_vendors(db)

    def vendors(self) -> list[VendorSummary]:
        with self.store.transaction() as db:
            rows = db.execute(
                """SELECT v.id, v.name, v.tax_id, COUNT(i.job_id) AS n FROM vendors v
                   LEFT JOIN invoice_index i ON i.vendor_id = v.id GROUP BY v.id ORDER BY v.name_key, v.id"""
            ).fetchall()
        return [VendorSummary(Vendor(r["id"], r["name"], r["tax_id"]), r["n"]) for r in rows]

    def vendor_invoices(self, vendor_id: int) -> tuple[Vendor, list[VendorInvoice]] | None:
        with self.store.transaction() as db:
            vendor = self._get_vendor(db, vendor_id)
            if vendor is None:
                return None
            rows = db.execute(
                """SELECT i.*, j.filename FROM invoice_index i JOIN jobs j ON j.id = i.job_id
                   WHERE i.vendor_id = ? ORDER BY i.invoice_date DESC, j.created_at DESC""",
                (vendor_id,),
            ).fetchall()
        return vendor, [
            VendorInvoice(
                r["job_id"], r["filename"], r["number_raw"], r["invoice_date"],
                r["total_cents"] / 100 if r["total_cents"] is not None else None, r["currency"],
            )
            for r in rows
        ]  # fmt: skip

    # --- duplicates ------------------------------------------------------------------

    def duplicates(self, job_id: str) -> list[Duplicate]:
        """Other invoices that look like this one, strongest first. Dismissed ones are included, marked."""
        with self.store.transaction() as db:
            mine = db.execute("SELECT * FROM invoice_index WHERE job_id = ?", (job_id,)).fetchone()
            if mine is None or mine["vendor_id"] is None:
                return []
            vendor_ids = {mine["vendor_id"]} | ({mine["suggested_vendor_id"]} - {None})
            marks = ",".join("?" * len(vendor_ids))
            others = db.execute(
                f"""SELECT i.*, j.filename FROM invoice_index i JOIN jobs j ON j.id = i.job_id
                    WHERE i.job_id != ? AND i.vendor_id IN ({marks})""",
                (job_id, *vendor_ids),
            ).fetchall()
            dismissed = {
                (r["job_a"] if r["job_b"] == job_id else r["job_b"])
                for r in db.execute(
                    "SELECT job_a, job_b FROM duplicate_dismissals WHERE job_a = ? OR job_b = ?", (job_id, job_id)
                )
            }

        me = _entry(mine)
        found = []
        for o in others:
            match = compare(me, _entry(o), same_vendor=o["vendor_id"] == mine["vendor_id"])
            if match is not None:
                found.append(
                    Duplicate(
                        o["job_id"], o["filename"], match.level, match.reason, o["job_id"] in dismissed,
                        o["number_raw"], o["invoice_date"],
                        o["total_cents"] / 100 if o["total_cents"] is not None else None, o["currency"],
                    )
                )  # fmt: skip
        return sorted(found, key=lambda d: (LEVELS.index(d.level), d.filename, d.job_id))

    def dismiss(self, job_id: str, other_id: str) -> None:
        """Remember that two invoices were looked at and are not duplicates (for both of them)."""
        a, b = sorted((job_id, other_id))
        with self.store.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO duplicate_dismissals (job_a, job_b, created_at) VALUES (?, ?, ?)",
                (a, b, _now()),
            )

    def restore(self, job_id: str, other_id: str) -> None:
        a, b = sorted((job_id, other_id))
        with self.store.transaction() as db:
            db.execute("DELETE FROM duplicate_dismissals WHERE job_a = ? AND job_b = ?", (a, b))


def _entry(row: sqlite3.Row) -> Entry:
    return Entry(row["number_key"], row["invoice_date"], row["total_cents"], row["currency"])
