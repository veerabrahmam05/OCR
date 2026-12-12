from __future__ import annotations

import imaplib
from email.message import EmailMessage
from types import SimpleNamespace

import pytest

from ocr_pipeline.api.store import JobStore
from ocr_pipeline.config import EmailSettings
from ocr_pipeline.invoices.intake import EmailIntake

PDF = b"%PDF-1.4\n%fake invoice\n"


def mail(sender="ap@vendor.com", subject="Invoice", attachments=(("inv.pdf", PDF, "application/pdf"),)) -> bytes:
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = sender, "me@example.com", subject
    m.set_content("see attached")
    for name, data, kind in attachments:
        main, sub = kind.split("/")
        m.add_attachment(data, maintype=main, subtype=sub, filename=name)
    return m.as_bytes()


class FakeImap:
    """Just enough IMAP: one folder of {uid: raw mail}. Records what it was asked to do."""

    def __init__(self, messages: dict[int, bytes], validity: int = 7, fail_login: bool = False):
        self.messages, self.validity, self.fail_login = messages, validity, fail_login
        self.commands: list[str] = []
        self.readonly: bool | None = None
        self.logged_out = False

    def login(self, user, password):
        if self.fail_login:
            raise imaplib.IMAP4.error("AUTHENTICATIONFAILED secret server text")
        self.commands.append("login")

    def select(self, folder, readonly=False):
        self.readonly = readonly
        return "OK", [b"1"]

    def response(self, name):
        return name, [str(self.validity).encode()]

    def uid(self, command, *args):
        self.commands.append(f"{command} {' '.join(str(a) for a in args if a)}")
        if command == "SEARCH":
            span = args[-1].removeprefix("UID ")
            low = int(span.split(":")[0])
            uids = sorted(self.messages)
            hits = [u for u in uids if u >= low] or uids[-1:]  # "n:*" always gives the newest
            return "OK", [" ".join(map(str, hits)).encode()]
        uid = int(args[0])
        if "RFC822.SIZE" in args[1]:
            return "OK", [f"{uid} (UID {uid} RFC822.SIZE {len(self.messages[uid])})".encode()]
        raw = self.messages[uid]
        return "OK", [(f"{uid} (UID {uid} BODY[] {{{len(raw)}}}".encode(), raw), b")"]

    def logout(self):
        self.logged_out = True


class FakeManager:
    def __init__(self, tmp_path):
        self.store = JobStore(tmp_path)
        self.submitted: list[tuple[str, bytes, object]] = []
        self.deleted: set[str] = set()
        self.fail: Exception | None = None

    def submit(self, filename, pdf, options):
        if self.fail:
            raise self.fail
        self.submitted.append((filename, pdf, options))
        return SimpleNamespace(id=f"job{len(self.submitted)}")

    def exists(self, job_id):
        return job_id not in self.deleted


@pytest.fixture
def manager(tmp_path):
    return FakeManager(tmp_path)


def intake(manager, server: FakeImap, **settings):
    cfg = EmailSettings(enabled=True, host="imap.test", import_existing=True, **settings)
    return EmailIntake(cfg, manager, lambda host, port: server, lambda: ("user", "pw"))


def test_pdf_attachment_becomes_an_invoice_job(manager):
    server = FakeImap({1: mail()})
    status = intake(manager, server).poll()
    assert status.last_error is None and status.last_imported == 1
    ((name, data, options),) = manager.submitted
    assert (name, data, options.schema_name) == ("inv.pdf", PDF, "invoice")
    (m,) = status.recent
    assert (m.sender, m.subject, m.outcome, m.job_ids) == ("ap@vendor.com", "Invoice", "imported", ["job1"])


def test_mailbox_is_only_read(manager):
    server = FakeImap({1: mail()})
    intake(manager, server).poll()
    assert server.readonly is True and server.logged_out
    fetches = [c for c in server.commands if c.startswith("FETCH")]
    assert fetches and all("BODY.PEEK[]" in c or "RFC822.SIZE" in c for c in fetches)
    assert not any(c.split()[0] in ("STORE", "COPY", "EXPUNGE") for c in server.commands)


def test_only_new_mail_is_handled_on_the_next_check(manager):
    server = FakeImap({1: mail()})
    worker = intake(manager, server)
    worker.poll()
    server.messages[2] = mail(attachments=(("two.pdf", PDF + b"2", "application/pdf"),))
    assert worker.poll().last_imported == 1
    assert [s[0] for s in manager.submitted] == ["inv.pdf", "two.pdf"]
    assert worker.poll().last_imported == 0  # nothing new


def test_existing_mail_is_skipped_on_first_connect_by_default(manager):
    server = FakeImap({1: mail(), 2: mail()})
    cfg = EmailSettings(enabled=True, host="imap.test")  # import_existing is off
    worker = EmailIntake(cfg, manager, lambda h, p: server, lambda: ("u", "p"))
    assert worker.poll().last_imported == 0 and manager.submitted == []
    server.messages[3] = mail(attachments=(("new.pdf", PDF + b"3", "application/pdf"),))
    assert worker.poll().last_imported == 1
    assert manager.submitted[0][0] == "new.pdf"


def test_same_pdf_is_not_imported_twice_but_may_return_after_its_job_is_deleted(manager):
    server = FakeImap({1: mail(), 2: mail(subject="Forwarded")})
    worker = intake(manager, server)
    status = worker.poll()
    assert len(manager.submitted) == 1
    assert sorted(m.outcome for m in status.recent) == ["duplicate_file", "imported"]
    manager.deleted.add("job1")
    server.messages[3] = mail(subject="Again")
    worker.poll()
    assert len(manager.submitted) == 2


def test_only_real_pdfs_are_taken(manager):
    fake = ("invoice.pdf", b"<html>not a pdf</html>", "application/pdf")
    text = ("notes.txt", b"hello", "text/plain")
    octet = ("scan.PDF", PDF + b"x", "application/octet-stream")  # mail clients often label PDFs this way
    server = FakeImap({1: mail(attachments=(fake, text)), 2: mail(attachments=(octet,))})
    status = intake(manager, server).poll()
    assert [s[0] for s in manager.submitted] == ["scan.PDF"]
    assert {m.uid: m.outcome for m in status.recent} == {1: "no_pdf", 2: "imported"}


def test_file_names_cannot_escape(manager):
    server = FakeImap({1: mail(attachments=(("..\\..\\evil<>.pdf", PDF, "application/pdf"),))})
    intake(manager, server).poll()
    assert manager.submitted[0][0] == "evil__.pdf"


def test_sender_allow_list(manager):
    server = FakeImap({
        1: mail(sender="Billing <AP@Vendor.com>"),
        2: mail(sender="x@other.com", attachments=(("b.pdf", PDF + b"b", "application/pdf"),)),
        3: mail(sender="boss@trusted.org", attachments=(("c.pdf", PDF + b"c", "application/pdf"),)),
    })
    status = intake(manager, server, allowed_senders=["ap@vendor.com", "@trusted.org"]).poll()
    assert [s[0] for s in manager.submitted] == ["inv.pdf", "c.pdf"]
    assert {m.uid: m.outcome for m in status.recent}[2] == "sender_not_allowed"


def test_size_and_count_limits(manager):
    big = ("big.pdf", PDF + b"0" * (1024 * 1024 + 10), "application/pdf")
    many = tuple((f"{i}.pdf", PDF + bytes([i]), "application/pdf") for i in range(5))
    server = FakeImap({1: mail(attachments=(big,)), 2: mail(attachments=many)})
    status = intake(manager, server, max_attachment_mb=1, max_per_message=3).poll()
    assert {m.uid: m.outcome for m in status.recent} == {1: "too_large", 2: "imported"}
    assert len(manager.submitted) == 3


def test_login_failure_is_reported_without_server_text_and_retried(manager):
    server = FakeImap({1: mail()}, fail_login=True)
    worker = intake(manager, server)
    status = worker.poll()
    assert "secret server text" not in (status.last_error or "") and "login" in status.last_error
    server.fail_login = False
    assert worker.poll().last_imported == 1 and worker.status().last_error is None


def test_missing_credentials_are_reported(manager, monkeypatch):
    monkeypatch.delenv("EMAIL_IMAP_USER", raising=False)
    monkeypatch.delenv("EMAIL_IMAP_PASSWORD", raising=False)
    monkeypatch.setattr("ocr_pipeline.invoices.intake.load_dotenv", lambda *a, **k: None)
    worker = EmailIntake(EmailSettings(enabled=True, host="h"), manager, lambda h, p: FakeImap({}))
    assert "EMAIL_IMAP_PASSWORD" in worker.poll().last_error


def test_an_unusable_llm_leaves_the_message_for_the_next_check(manager):
    server = FakeImap({1: mail()})
    worker = intake(manager, server)
    manager.fail = ValueError("LLM provider 'ollama' is not usable")
    assert "not usable" in worker.poll().last_error and worker.recent() == []
    manager.fail = None
    assert worker.poll().last_imported == 1  # not lost


def test_folder_renumbering_starts_over(manager):
    server = FakeImap({1: mail()}, validity=1)
    worker = intake(manager, server)
    worker.poll()
    server.validity, server.messages = 2, {1: mail(attachments=(("new.pdf", PDF + b"n", "application/pdf"),))}
    worker.poll()
    assert [s[0] for s in manager.submitted] == ["inv.pdf", "new.pdf"]


def test_host_is_required_when_enabled():
    with pytest.raises(ValueError, match="host"):
        EmailSettings(enabled=True)
    assert EmailSettings().enabled is False
