"""Persistent job storage: a SQLite database plus one folder of files per job.

    data/ocr.db              job rows and the correction log
    data/jobs/{id}/
        original.pdf         the upload, kept so a job can be run again
        processed.pdf        OCR'd, unrotated copy that page images are rendered from
        document.json        ExtractedDocument (pages, words, blocks)
        result.json          ExtractionResult exactly as the LLM step produced it

Large data lives in files and is read whole when needed; the database only holds
what is listed or queried. Corrections are an append-only log, so the history of
every field is kept; the current correction of a field is its latest "set" row
unless a later "revert" row cancels it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

ORIGINAL_PDF = "original.pdf"
PROCESSED_PDF = "processed.pdf"
DOCUMENT_JSON = "document.json"
RESULT_JSON = "result.json"

_JOB_ID = re.compile(r"^[0-9a-f]{32}$")


def _retry[T](action: Callable[[], T], attempts: int = 10, delay: float = 0.05) -> T:
    """Run a file operation, retrying briefly on Windows sharing violations.

    Windows refuses to open or replace a file for a moment while another thread is
    replacing it or an antivirus scanner has it open.
    """
    for _ in range(attempts - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(delay)
    return action()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    filename     TEXT NOT NULL,
    status       TEXT NOT NULL,
    error        TEXT,
    options_json TEXT NOT NULL,
    page_count   INTEGER,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    field      TEXT NOT NULL,
    action     TEXT NOT NULL CHECK (action IN ('set', 'revert')),
    old_value  TEXT,
    new_value  TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS corrections_job ON corrections(job_id);
"""


@dataclass(frozen=True)
class JobRow:
    id: str
    filename: str
    status: str
    error: str | None
    options_json: str
    page_count: int | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ActiveCorrection:
    field: str
    value: Any
    corrected_at: datetime


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.jobs_dir = root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        # One connection shared by the worker threads, serialised by a lock.
        self._db = sqlite3.connect(root / "ocr.db", check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def add_tables(self, script: str) -> None:
        """Create more tables in the same database (``CREATE TABLE IF NOT EXISTS`` statements)."""
        with self._lock:
            self._db.executescript(script)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run several statements as one: all are kept, or none if the block raises."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # --- job rows --------------------------------------------------------------------

    def save_job(self, row: JobRow) -> None:
        with self._lock:
            self._db.execute(
                """INSERT INTO jobs (id, filename, status, error, options_json, page_count, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET status=excluded.status, error=excluded.error,
                       page_count=excluded.page_count, updated_at=excluded.updated_at""",
                (
                    row.id,
                    row.filename,
                    row.status,
                    row.error,
                    row.options_json,
                    row.page_count,
                    row.created_at.isoformat(),
                    row.updated_at.isoformat(),
                ),
            )

    def load_jobs(self) -> list[JobRow]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM jobs ORDER BY created_at").fetchall()
        return [
            JobRow(
                id=r["id"],
                filename=r["filename"],
                status=r["status"],
                error=r["error"],
                options_json=r["options_json"],
                page_count=r["page_count"],
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM corrections WHERE job_id = ?", (job_id,))
            self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    # --- files -----------------------------------------------------------------------

    def job_dir(self, job_id: str) -> Path:
        if not _JOB_ID.match(job_id):  # ids become paths: never trust their shape
            raise ValueError(f"invalid job id {job_id!r}")
        return self.jobs_dir / job_id

    def path(self, job_id: str, name: str) -> Path:
        return self.job_dir(job_id) / name

    def write_bytes(self, job_id: str, name: str, data: bytes) -> None:
        target = self.path(job_id, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        _retry(lambda: tmp.write_bytes(data))
        _retry(lambda: os.replace(tmp, target))  # readers never see a half-written file

    def write_model(self, job_id: str, name: str, model: BaseModel) -> None:
        self.write_bytes(job_id, name, model.model_dump_json().encode("utf-8"))

    def read_bytes(self, job_id: str, name: str) -> bytes | None:
        path = self.path(job_id, name)
        return _retry(path.read_bytes) if path.is_file() else None

    def read_model[M: BaseModel](self, job_id: str, name: str, model: type[M]) -> M | None:
        data = self.read_bytes(job_id, name)
        return model.model_validate_json(data) if data is not None else None

    # --- corrections -----------------------------------------------------------------

    def add_correction(
        self, job_id: str, field: str, action: str, old_value: Any, new_value: Any, at: datetime
    ) -> None:
        with self._lock:
            self._db.execute(
                """INSERT INTO corrections (job_id, field, action, old_value, new_value, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (job_id, field, action, json.dumps(old_value), json.dumps(new_value), at.isoformat()),
            )

    def active_corrections(self, job_id: str) -> list[ActiveCorrection]:
        """Current correction per field, in the order they were made."""
        with self._lock:
            rows = self._db.execute(
                "SELECT field, action, new_value, created_at FROM corrections WHERE job_id = ? ORDER BY id",
                (job_id,),
            ).fetchall()
        active: dict[str, ActiveCorrection] = {}
        for r in rows:
            active.pop(r["field"], None)  # re-insert so order follows the latest change
            if r["action"] == "set":
                active[r["field"]] = ActiveCorrection(
                    r["field"], json.loads(r["new_value"]), datetime.fromisoformat(r["created_at"])
                )
        return list(active.values())

    def correction_count(self, job_id: str) -> int:
        """All log rows, reverts included (for tests and auditing)."""
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM corrections WHERE job_id = ?", (job_id,)).fetchone()[0]
