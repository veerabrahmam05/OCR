"""Invoices by email: new mail in an IMAP folder becomes invoice jobs.

Safety rules this module keeps:

* The mailbox is only read (``BODY.PEEK``, read-only select). Nothing is marked read,
  moved or deleted; which mail was handled is remembered here, in our own database.
* Only PDFs are taken, checked by their first bytes, and capped in size and number.
* Mail from senders outside ``allowed_senders`` is skipped. (The From header can be
  forged, so this keeps out noise, it does not prove who wrote the mail.)
* The same PDF is never imported twice, however many times it is forwarded.
* The password is read from the environment only and never logged or stored.
"""

from __future__ import annotations

import email
import hashlib
import imaplib
import json
import logging
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from ocr_pipeline.api.options import JobOptions
from ocr_pipeline.config import EmailSettings

log = logging.getLogger(__name__)

USER_VAR, PASSWORD_VAR = "EMAIL_IMAP_USER", "EMAIL_IMAP_PASSWORD"
_ENV_FILE = Path(__file__).parents[3] / ".env"

SCHEMA = """
CREATE TABLE IF NOT EXISTS email_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS email_messages (
    uidvalidity INTEGER NOT NULL,
    uid         INTEGER NOT NULL,
    sender      TEXT,
    subject     TEXT,
    outcome     TEXT NOT NULL,
    job_ids     TEXT NOT NULL,
    handled_at  TEXT NOT NULL,
    PRIMARY KEY (uidvalidity, uid)
);
CREATE TABLE IF NOT EXISTS email_files (
    sha256 TEXT PRIMARY KEY,
    job_id TEXT NOT NULL
);
"""

_BODY = re.compile(rb"BODY\[\]|RFC822")
MAX_SUBJECT = 200


class Submitter(Protocol):
    """What intake needs from the job manager."""

    store: Any

    def submit(self, filename: str, pdf: bytes, options: JobOptions) -> Any: ...

    def exists(self, job_id: str) -> bool: ...


@dataclass
class MessageLog:
    uid: int
    sender: str | None
    subject: str | None
    outcome: str  # imported | no_pdf | sender_not_allowed | too_large | duplicate_file | partly_imported
    job_ids: list[str]
    handled_at: datetime


@dataclass
class IntakeStatus:
    enabled: bool
    last_poll_at: datetime | None = None
    last_error: str | None = None
    last_imported: int = 0
    recent: list[MessageLog] = field(default_factory=list)


class EmailIntake:
    def __init__(
        self,
        settings: EmailSettings,
        manager: Submitter,
        imap_factory: Callable[[str, int], imaplib.IMAP4] = imaplib.IMAP4_SSL,
        credentials: Callable[[], tuple[str, str]] | None = None,
    ):
        self.settings = settings
        self.manager = manager
        self._imap = imap_factory
        self._credentials = credentials or _env_credentials
        self.store = manager.store
        self.store.add_tables(SCHEMA)
        self._poll_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_poll_at: datetime | None = None
        self._last_error: str | None = None
        self._last_imported = 0

    # --- running ---------------------------------------------------------------------

    def start(self) -> None:
        if self._thread or not self.settings.enabled:
            return
        self._thread = threading.Thread(target=self._loop, name="email-intake", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self.settings.poll_seconds)

    def status(self) -> IntakeStatus:
        return IntakeStatus(
            self.settings.enabled, self._last_poll_at, self._last_error, self._last_imported, self.recent()
        )

    def recent(self, limit: int = 20) -> list[MessageLog]:
        with self.store.transaction() as db:
            rows = db.execute(
                "SELECT uid, sender, subject, outcome, job_ids, handled_at FROM email_messages "
                "ORDER BY handled_at DESC, uid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            MessageLog(r["uid"], r["sender"], r["subject"], r["outcome"], json.loads(r["job_ids"]),
                       datetime.fromisoformat(r["handled_at"]))
            for r in rows
        ]  # fmt: skip

    # --- one check of the mailbox ----------------------------------------------------

    def poll(self) -> IntakeStatus:
        """Look for new mail once. Never raises: a failure is kept in the status."""
        with self._poll_lock:
            imported = 0
            try:
                imported = self._poll()
                self._last_error = None
            except Exception as e:  # noqa: BLE001 - network, login, parsing: report it, try again next time
                # The server's own reply (never the password) goes to the console only, to help debug.
                log.warning("email intake failed: %s: %s", type(e).__name__, e)
                self._last_error = _describe(e)
            self._last_poll_at = datetime.now(UTC)
            self._last_imported = imported
        return self.status()

    def _poll(self) -> int:
        user, password = self._credentials()
        conn = self._imap(self.settings.host, self.settings.port)
        try:
            conn.login(user, password)
            status, _ = conn.select(self.settings.folder, readonly=True)
            if status != "OK":
                raise RuntimeError(f"cannot open folder {self.settings.folder!r}")
            validity = _uidvalidity(conn)
            last = self._last_uid(validity, conn)
            imported = 0
            for uid in self._new_uids(conn, last):
                imported += self._handle(conn, validity, uid)
                self._set_last_uid(validity, uid)  # only after the message is fully handled
            return imported
        finally:
            try:
                conn.logout()
            except Exception:  # noqa: BLE001, S110 - closing a broken connection
                pass

    def _last_uid(self, validity: int, conn: imaplib.IMAP4) -> int:
        """The newest message already handled. On first contact: everything present (or nothing)."""
        with self.store.transaction() as db:
            row = db.execute("SELECT value FROM email_state WHERE key = 'last_uid'").fetchone()
            seen = db.execute("SELECT value FROM email_state WHERE key = 'uidvalidity'").fetchone()
        if row and seen and int(seen["value"]) == validity:
            return int(row["value"])
        # First connection, or the server renumbered the folder (UIDVALIDITY changed).
        baseline = 0 if self.settings.import_existing else max(self._search(conn, "1:*"), default=0)
        self._set_state(validity, baseline)
        return baseline

    def _set_last_uid(self, validity: int, uid: int) -> None:
        self._set_state(validity, uid)

    def _set_state(self, validity: int, uid: int) -> None:
        with self.store.transaction() as db:
            for key, value in (("uidvalidity", validity), ("last_uid", uid)):
                db.execute(
                    "INSERT INTO email_state (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, str(value)),
                )

    @staticmethod
    def _search(conn: imaplib.IMAP4, span: str) -> list[int]:
        status, data = conn.uid("SEARCH", None, f"UID {span}")
        if status != "OK":
            raise RuntimeError("mailbox search failed")
        return sorted(int(x) for x in (data[0] or b"").split())

    def _new_uids(self, conn: imaplib.IMAP4, last: int) -> list[int]:
        # "n:*" always includes the newest message, even when it is older than n.
        return [u for u in self._search(conn, f"{last + 1}:*") if u > last]

    # --- one message -----------------------------------------------------------------

    def _handle(self, conn: imaplib.IMAP4, validity: int, uid: int) -> int:
        cap = self.settings.max_attachment_mb * 1024 * 1024
        size = _fetch_size(conn, uid)
        if size is not None and size > cap * 2:  # base64 makes mail about a third bigger
            self._record(validity, uid, None, None, "too_large", [])
            return 0
        message = _fetch_message(conn, uid)
        sender = parseaddr(str(message.get("From", "")))[1].lower() or None
        subject = " ".join(str(message.get("Subject", "")).split())[:MAX_SUBJECT] or None
        if not self._allowed(sender):
            self._record(validity, uid, sender, subject, "sender_not_allowed", [])
            return 0

        job_ids: list[str] = []
        skipped_big = skipped_dup = 0
        pdfs = list(_pdf_attachments(message))
        for name, data in pdfs[: self.settings.max_per_message]:
            if len(data) > cap:
                skipped_big += 1
                continue
            digest = hashlib.sha256(data).hexdigest()
            if self._known_file(digest):
                skipped_dup += 1
                continue
            job = self.manager.submit(name, data, JobOptions(schema_name="invoice"))
            self._remember_file(digest, job.id)
            job_ids.append(job.id)
        if job_ids:
            outcome = "imported" if not (skipped_big or skipped_dup) else "partly_imported"
        elif skipped_dup:
            outcome = "duplicate_file"
        elif skipped_big:
            outcome = "too_large"
        else:
            outcome = "no_pdf"
        self._record(validity, uid, sender, subject, outcome, job_ids)
        return len(job_ids)

    def _allowed(self, sender: str | None) -> bool:
        allowed = [a.strip().lower() for a in self.settings.allowed_senders if a.strip()]
        if not allowed:
            return True
        if not sender:
            return False
        return any(sender == a or (a.startswith("@") and sender.endswith(a)) for a in allowed)

    def _known_file(self, digest: str) -> bool:
        with self.store.transaction() as db:
            row = db.execute("SELECT job_id FROM email_files WHERE sha256 = ?", (digest,)).fetchone()
        # A job deleted since may be imported again.
        return bool(row) and self.manager.exists(row["job_id"])

    def _remember_file(self, digest: str, job_id: str) -> None:
        with self.store.transaction() as db:
            db.execute("INSERT OR REPLACE INTO email_files (sha256, job_id) VALUES (?, ?)", (digest, job_id))

    def _record(self, validity: int, uid: int, sender, subject, outcome: str, job_ids: list[str]) -> None:
        with self.store.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO email_messages "
                "(uidvalidity, uid, sender, subject, outcome, job_ids, handled_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (validity, uid, sender, subject, outcome, json.dumps(job_ids), datetime.now(UTC).isoformat()),
            )


# --- helpers ------------------------------------------------------------------------------


def _env_credentials() -> tuple[str, str]:
    load_dotenv(_ENV_FILE, override=False)
    user, password = os.environ.get(USER_VAR, ""), os.environ.get(PASSWORD_VAR, "")
    if not user or not password:
        raise RuntimeError(f"set {USER_VAR} and {PASSWORD_VAR} in the environment or backend/.env")
    return user, password


def _describe(e: Exception) -> str:
    """A message safe to show: login failures are named, never echoed with server text."""
    if isinstance(e, imaplib.IMAP4.error):
        return "the mail server refused the request (wrong login, or IMAP is switched off for the account)"
    if isinstance(e, OSError):
        return f"cannot reach the mail server ({type(e).__name__})"
    return str(e) or type(e).__name__


def _uidvalidity(conn: imaplib.IMAP4) -> int:
    _, data = conn.response("UIDVALIDITY")
    try:
        return int(data[0])
    except (TypeError, ValueError, IndexError) as e:
        raise RuntimeError("the mail server gave no UIDVALIDITY") from e


def _fetch_size(conn: imaplib.IMAP4, uid: int) -> int | None:
    status, data = conn.uid("FETCH", str(uid), "(RFC822.SIZE)")
    if status != "OK" or not data or data[0] is None:
        return None
    head = data[0][0] if isinstance(data[0], tuple) else data[0]
    found = re.search(rb"RFC822\.SIZE (\d+)", head)
    return int(found.group(1)) if found else None


def _fetch_message(conn: imaplib.IMAP4, uid: int) -> EmailMessage:
    status, data = conn.uid("FETCH", str(uid), "(BODY.PEEK[])")  # PEEK: does not mark it read
    if status != "OK":
        raise RuntimeError(f"cannot read message {uid}")
    for part in data:
        if isinstance(part, tuple) and _BODY.search(part[0]):
            return email.message_from_bytes(part[1], policy=policy.default)  # type: ignore[return-value]
    raise RuntimeError(f"message {uid} came back empty")


def _pdf_attachments(message: EmailMessage):
    """(file name, bytes) of each attached PDF. The content must start like a PDF."""
    for part in message.walk():
        if part.is_multipart():
            continue
        name = part.get_filename() or ""
        kind = part.get_content_type()
        looks_pdf = kind == "application/pdf" or (
            kind in ("application/octet-stream", "application/x-pdf") and name.lower().endswith(".pdf")
        )
        if not looks_pdf:
            continue
        data = part.get_payload(decode=True)
        if isinstance(data, bytes) and data.lstrip()[:5] == b"%PDF-":
            yield _safe_name(name), data


def _safe_name(name: str) -> str:
    base = re.split(r"[\\/]", name)[-1].strip()
    base = re.sub(r"[^\w.\- ()]", "_", base)[:120]
    if not base:
        return "attachment.pdf"
    return base if base.lower().endswith(".pdf") else base + ".pdf"
