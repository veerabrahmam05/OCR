"""Job manager: persistent job store, background runner and user corrections.

Jobs survive restarts (see ``store.py``). Jobs that were still running when the
server stopped are queued again from their original PDF. PyMuPDF is not
thread-safe, so every PDF operation (reading, OCR, rendering) holds ``PDF_LOCK``;
LLM calls run outside it so several jobs can wait on the network at once.
"""

from __future__ import annotations

import copy
import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ocr_pipeline.api.options import JobOptions, apply_options
from ocr_pipeline.api.store import (
    DOCUMENT_JSON,
    ORIGINAL_PDF,
    PROCESSED_PDF,
    RESULT_JSON,
    JobRow,
    JobStore,
)
from ocr_pipeline.config import LLMSettings, Settings
from ocr_pipeline.extract import OcrEngine, create_engine
from ocr_pipeline.invoices.checks import check_invoice
from ocr_pipeline.invoices.export import InvoiceExport
from ocr_pipeline.invoices.registry import (
    APPROVED,
    NEEDS_REVIEW,
    REJECTED,
    Duplicate,
    Event,
    Export,
    InvoiceRegistry,
    Review,
    VendorLink,
)
from ocr_pipeline.invoices.review import Blocker, find_blockers
from ocr_pipeline.linking import link_sources
from ocr_pipeline.linking.paths import assign, empty_fields, resolve
from ocr_pipeline.llm import LLMProvider, create_provider, extract
from ocr_pipeline.llm.schema import FREE_FORM_SCHEMA, DataMismatch, TargetSchema
from ocr_pipeline.models.document import ExtractedDocument
from ocr_pipeline.models.extraction import Correction, ExtractionResult
from ocr_pipeline.pipeline import page_images_for, read_pdf

log = logging.getLogger(__name__)

PDF_LOCK = threading.RLock()

ProviderFactory = Callable[[LLMSettings], LLMProvider]

_CACHE_SIZE = 16  # parsed documents/results kept in memory


class JobStatus(StrEnum):
    QUEUED = "queued"
    CLASSIFYING = "classifying"
    EXTRACTING_TEXT = "extracting_text"  # OCR + layout + Markdown
    EXTRACTING_DATA = "extracting_data"  # LLM
    LINKING = "linking"
    DONE = "done"
    FAILED = "failed"

    @property
    def finished(self) -> bool:
        return self in (JobStatus.DONE, JobStatus.FAILED)


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Job:
    """What is kept in memory per job; PDFs, text and results are on disk."""

    id: str
    filename: str
    options: JobOptions
    settings: Settings
    status: JobStatus = JobStatus.QUEUED
    error: str | None = None
    page_count: int | None = None
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)

    def row(self) -> JobRow:
        return JobRow(
            id=self.id,
            filename=self.filename,
            status=self.status.value,
            error=self.error,
            options_json=self.options.model_dump_json(),
            page_count=self.page_count,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


@dataclass(frozen=True)
class EmptyField:
    field: str  # JSON path
    type: str  # string | number | integer | boolean
    format: str | None = None  # e.g. "date"


@dataclass(frozen=True)
class CorrectedResult:
    result: ExtractionResult  # data with the corrections applied
    original_data: dict[str, Any]  # data as the LLM returned it
    corrections: list[Correction]
    empty_fields: list[EmptyField]  # schema fields still without a value, for filling in


def _short(error: ValueError) -> str:
    """A readable reason, without pydantic's model names, input echo and docs links."""
    if isinstance(error, DataMismatch) and error.messages:
        return "; ".join(dict.fromkeys(error.messages))
    return str(error)


class CorrectionError(ValueError):
    """One or more corrections were rejected; ``errors`` maps fields to reasons."""

    def __init__(self, errors: list[tuple[str | None, str]]):
        self.errors = errors
        super().__init__("; ".join(f"{f}: {m}" if f else m for f, m in errors))


class ApprovalBlocked(RuntimeError):
    """The invoice has problems that need an override note to approve it anyway."""

    def __init__(self, blockers: list[Blocker]):
        self.blockers = blockers
        super().__init__("; ".join(b.message for b in blockers))


@dataclass(frozen=True)
class ReviewInfo:
    review: Review
    blockers: list[Blocker]  # what stands in the way of approving, while it waits for review
    events: list[Event]


class JobManager:
    def __init__(
        self,
        settings: Settings,
        provider_factory: ProviderFactory = create_provider,
        engine: OcrEngine | None = None,
    ):
        self.settings = settings
        self.provider_factory = provider_factory
        self._engine = engine
        self.store = JobStore(settings.storage.root)
        self.invoices = InvoiceRegistry(self.store)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()  # job dict and cache
        self._correct_lock = threading.Lock()  # one correction at a time
        self._cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=settings.api.workers, thread_name_prefix="job")
        self._restore()

    # --- jobs ------------------------------------------------------------------------

    def submit(self, filename: str, pdf: bytes, options: JobOptions) -> Job:
        job_settings = apply_options(self.settings, options)
        self._check_provider(job_settings, options)
        job = Job(id=uuid.uuid4().hex, filename=filename, options=options, settings=job_settings)
        self.store.write_bytes(job.id, ORIGINAL_PDF, pdf)
        self.store.save_job(job.row())
        with self._lock:
            self._jobs[job.id] = job
        self._pool.submit(self._run, job)
        return job

    def _check_provider(self, job_settings: Settings, options: JobOptions) -> None:
        """Fail fast on configuration problems (e.g. no Ollama model, no credentials)."""
        if not options.extract_data:
            return
        try:
            provider = self.provider_factory(job_settings.llm)
            if job_settings.llm.page_images != "off":
                provider.check_images()
        except Exception as e:
            raise ValueError(f"LLM provider {job_settings.llm.provider!r} is not usable: {e}") from e

    def rerun(self, job: Job) -> None:
        """Run a failed job again from its stored PDF.

        The job's own options are kept, but they are applied to the server settings as they
        are now, so a fixed configuration (another default provider, a new tunnel URL) takes
        effect. Raises RuntimeError unless the job failed, ValueError if the LLM is unusable.
        """
        with self._lock:
            if job.status != JobStatus.FAILED:
                raise RuntimeError("only a failed job can be processed again")
            settings = apply_options(self.settings, job.options)
            self._check_provider(settings, job.options)
            job.settings = settings
            self._update(job, status=JobStatus.QUEUED, error=None)
        self._pool.submit(self._run, job)

    def exists(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if not job.status.finished:
                raise RuntimeError("job is still running")
            del self._jobs[job_id]
            for kind in (DOCUMENT_JSON, RESULT_JSON):
                self._cache.pop((job_id, kind), None)
        self.store.delete_job(job_id)
        self.invoices.forget(job_id)
        return True

    def shutdown(self) -> None:
        # The store stays open: a job still running may record its final status.
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _restore(self) -> None:
        """Load stored jobs; queue again the ones a restart interrupted."""
        for row in self.store.load_jobs():
            options = JobOptions.model_validate_json(row.options_json)
            job = Job(
                id=row.id,
                filename=row.filename,
                options=options,
                settings=apply_options(self.settings, options),
                status=JobStatus(row.status),
                error=row.error,
                page_count=row.page_count,
                created_at=row.created_at,
                updated_at=row.updated_at,
            )
            self._jobs[job.id] = job
            if job.status == JobStatus.DONE and not self.invoices.indexed(job.id):
                self._index_invoice(job)  # finished before invoices were indexed
            if job.status.finished:
                continue
            if self.store.path(job.id, ORIGINAL_PDF).is_file():
                log.info("re-queueing job %s interrupted by a restart", job.id)
                self._update(job, status=JobStatus.QUEUED, error=None)
                self._pool.submit(self._run, job)
            else:
                self._update(job, status=JobStatus.FAILED, error="interrupted by a server restart")

    def _update(self, job: Job, **changes: Any) -> None:
        for name, value in changes.items():
            setattr(job, name, JobStatus(value) if name == "status" else value)
        job.updated_at = _now()
        self.store.save_job(job.row())

    # --- stored outputs --------------------------------------------------------------

    def _cached[T](self, job_id: str, kind: str, load: Callable[[], T | None]) -> T | None:
        key = (job_id, kind)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        value = load()
        if value is not None:  # not cached while missing: it may be written later
            self._remember(key, value)
        return value

    def _remember(self, key: tuple[str, str], value: Any) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)

    def document(self, job: Job) -> ExtractedDocument | None:
        return self._cached(
            job.id, DOCUMENT_JSON, lambda: self.store.read_model(job.id, DOCUMENT_JSON, ExtractedDocument)
        )

    def raw_result(self, job: Job) -> ExtractionResult | None:
        return self._cached(
            job.id, RESULT_JSON, lambda: self.store.read_model(job.id, RESULT_JSON, ExtractionResult)
        )

    def processed_pdf_path(self, job: Job) -> Path | None:
        path = self.store.path(job.id, PROCESSED_PDF)
        return path if path.is_file() else None

    # --- invoices --------------------------------------------------------------------

    @staticmethod
    def is_invoice(job: Job) -> bool:
        return job.options.schema_name == "invoice"

    def _index_invoice(self, job: Job) -> None:
        """Record the invoice's current data for vendor matching and duplicate detection."""
        if not self.is_invoice(job) or job.status != JobStatus.DONE:
            return
        try:
            current = self.result(job)
            if current is not None:
                self.invoices.reindex(job.id, current.result.data)
        except Exception:  # a failure here must never fail the extraction or a correction
            log.exception("could not index invoice %s", job.id)

    def _log_invoice(self, job: Job, kind: str, detail: dict | None = None) -> None:
        if self.is_invoice(job):
            self.invoices.log(job.id, kind, detail)

    def require_editable(self, job: Job) -> None:
        """Approved and rejected invoices are locked: reopen one to change it."""
        review = self.invoices.review(job.id) if self.is_invoice(job) else None
        if review is not None and review.status != NEEDS_REVIEW:
            raise RuntimeError(f"this invoice is {review.status}: reopen it to make changes")

    def review(self, job: Job) -> ReviewInfo | None:
        """Status, blockers and history of an indexed invoice job; None for any other job."""
        if not self.is_invoice(job):
            return None
        review = self.invoices.review(job.id)
        if review is None:
            return None
        return ReviewInfo(
            review,
            self._blockers(job) if review.status == NEEDS_REVIEW else [],
            self.invoices.events(job.id),
        )

    def _blockers(self, job: Job) -> list[Blocker]:
        current = self.result(job)
        if current is None:
            return []
        return find_blockers(check_invoice(current.result.data), self.invoices.duplicates(job.id))

    def _require_review(self, job: Job, *allowed: str) -> Review:
        review = self.invoices.review(job.id) if self.is_invoice(job) else None
        if review is None:
            raise RuntimeError("not an invoice job with extracted data")
        if review.status not in allowed:
            raise RuntimeError(f"this invoice is {review.status}")
        return review

    def approve(self, job: Job, override_note: str | None = None) -> None:
        """Approve an invoice. Blockers need ``override_note``; without it ApprovalBlocked is raised."""
        with self._correct_lock:  # no correction may slip in between the check and the approval
            self._require_review(job, NEEDS_REVIEW)
            blockers = self._blockers(job)
            note = (override_note or "").strip() or None
            if blockers and note is None:
                raise ApprovalBlocked(blockers)
            detail = {"overrode": [b.message for b in blockers]} if blockers else None
            self.invoices.set_status(job.id, APPROVED, "approved", note, detail)

    def reject(self, job: Job, reason: str) -> None:
        reason = reason.strip()
        if not reason:
            raise ValueError("say why the invoice is rejected")
        with self._correct_lock:
            self._require_review(job, NEEDS_REVIEW)
            self.invoices.set_status(job.id, REJECTED, "rejected", reason)

    def reopen(self, job: Job) -> None:
        """Put an approved or rejected invoice back to waiting for review."""
        with self._correct_lock:
            self._require_review(job, APPROVED, REJECTED)
            self.invoices.set_status(job.id, NEEDS_REVIEW, "reopened")

    def create_export(self, job_ids: list[str] | None = None) -> Export:
        """Export the given invoices, or every approved one. They become locked as "exported"."""
        with self._correct_lock:
            ids = job_ids if job_ids is not None else self.invoices.approved_ids()
            if not ids:
                raise RuntimeError("there are no approved invoices to export")
            return self.invoices.create_export(ids)

    def export_records(self, export: Export) -> list[InvoiceExport]:
        """What goes into the files of an export. Invoices deleted since are left out."""
        records = []
        for job_id in export.job_ids:
            job = self._jobs.get(job_id)
            current = self.result(job) if job else None
            review = self.invoices.review(job_id)
            if job is None or current is None or review is None:
                continue
            vendor = (self.invoices.link(job_id) or VendorLink(None, False, None)).vendor
            records.append(
                InvoiceExport(
                    job_id, job.filename, current.result.data,
                    vendor.id if vendor else None, vendor.name if vendor else None, vendor.tax_id if vendor else None,
                    review.decided_at, review.note,
                )
            )  # fmt: skip
        return records

    def invoice_links(self, job: Job) -> tuple[VendorLink, list[Duplicate]] | None:
        """Vendor and look-alike invoices; None unless this is an indexed invoice job."""
        if not self.is_invoice(job):
            return None
        link = self.invoices.link(job.id)
        return (link, self.invoices.duplicates(job.id)) if link is not None else None

    # --- corrections -----------------------------------------------------------------

    @staticmethod
    def _schema(job: Job) -> TargetSchema:
        return TargetSchema(job.options.target_schema() or FREE_FORM_SCHEMA)

    def result(self, job: Job) -> CorrectedResult | None:
        raw = self.raw_result(job)
        if raw is None:
            return None
        data = copy.deepcopy(raw.data)
        corrections = []
        for c in self.store.active_corrections(job.id):
            found, original = resolve(raw.data, c.field)
            # A field the model left out entirely is created when it is filled in.
            if assign(data, c.field, c.value, create=not found):
                corrections.append(
                    Correction(field=c.field, value=c.value, original_value=original, corrected_at=c.corrected_at)
                )
        empty = [EmptyField(*e) for e in empty_fields(data, self._schema(job).strict)]
        return CorrectedResult(raw.model_copy(update={"data": data}), raw.data, corrections, empty)

    def correct(self, job: Job, changes: list[tuple[str, Any]]) -> None:
        """Save several corrections at once: all are applied, or none.

        The data with every change applied must match the job's schema. Raises
        RuntimeError if the job has no data yet, CorrectionError naming the fields
        that were rejected and why.
        """
        changes = list(dict(changes).items())  # the last change of a field wins
        with self._correct_lock:  # validation must see the latest data
            self.require_editable(job)
            current = self._current(job)
            schema = self._schema(job)
            fillable = {e.field for e in current.empty_fields}
            base = current.result.data

            errors: list[tuple[str | None, str]] = []
            for field, value in changes:
                found, old = resolve(base, field)
                if not found and field not in fillable:
                    errors.append((field, "no such field in the extracted data or the schema"))
                elif isinstance(old, dict | list):
                    errors.append((field, "not a single value; correct its fields one by one"))
                elif isinstance(value, dict | list):
                    errors.append((field, "a corrected value must be a string, number, boolean or null"))
            if errors:
                raise CorrectionError(errors)

            def apply(data: dict, items: list[tuple[str, Any]]) -> dict:
                for field, value in items:
                    assign(data, field, value, create=field in fillable)
                return data

            try:
                cleaned = schema.validate(apply(copy.deepcopy(base), changes))
            except ValueError as e:
                # Name the culprits: check each change on its own.
                for field, value in changes:
                    try:
                        schema.validate(apply(copy.deepcopy(base), [(field, value)]))
                    except ValueError as single:
                        errors.append((field, _short(single)))
                raise CorrectionError(errors or [(None, _short(e))]) from e

            now = _now()
            made = []
            for field, value in changes:
                # Keep the schema's coerced form, e.g. "410.5" -> 410.5 for a number field.
                found_clean, coerced = resolve(cleaned, field)
                if found_clean:
                    value = coerced
                _, old = resolve(base, field)
                _, original = resolve(current.original_data, field)
                same = value == original and type(value) is type(original)
                action = "revert" if same else "set"  # back to the extracted value: no correction left
                self.store.add_correction(job.id, field, action, old, value, now)
                made.append({"field": field, "from": old, "to": value})
            self._index_invoice(job)
            self._log_invoice(job, "corrected", {"changes": made})

    def revert(self, job: Job, field: str) -> bool:
        with self._correct_lock:
            self.require_editable(job)
            current = self._current(job)
            correction = next((c for c in current.corrections if c.field == field), None)
            if correction is None:
                return False
            self.store.add_correction(job.id, field, "revert", correction.value, correction.original_value, _now())
            self._index_invoice(job)
            self._log_invoice(
                job, "corrected", {"changes": [{"field": field, "from": correction.value, "to": correction.original_value}]}
            )
            return True

    def _current(self, job: Job) -> CorrectedResult:
        current = self.result(job) if job.status == JobStatus.DONE else None
        if current is None:
            raise RuntimeError(f"job has no extracted data to correct (status: {job.status})")
        return current

    # --- runner ----------------------------------------------------------------------

    def _engine_for(self, settings: Settings) -> OcrEngine:
        if self._engine is not None and settings.ocr == self.settings.ocr:
            return self._engine
        engine = create_engine(settings.ocr)
        if settings.ocr == self.settings.ocr:
            self._engine = engine
        return engine

    def _run(self, job: Job) -> None:
        try:
            pdf = self.store.read_bytes(job.id, ORIGINAL_PDF)
            if pdf is None:
                raise FileNotFoundError("the uploaded PDF is missing from the job folder")
            with PDF_LOCK:
                document, processed = read_pdf(
                    pdf,
                    job.settings,
                    self._engine_for(job.settings),
                    on_stage=lambda stage: self._update(job, status=stage),
                    keep_processed_pdf=True,
                )
            document = document.model_copy(update={"source": job.filename})
            self.store.write_bytes(job.id, PROCESSED_PDF, processed)
            self.store.write_model(job.id, DOCUMENT_JSON, document)
            self._remember((job.id, DOCUMENT_JSON), document)
            self._update(job, page_count=document.page_count)

            if job.options.extract_data:
                self._update(job, status=JobStatus.EXTRACTING_DATA)
                with PDF_LOCK:
                    images = page_images_for(document, processed, job.settings.llm)
                provider = self.provider_factory(job.settings.llm)
                date_order = job.settings.documents.date_order
                result = extract(
                    document,
                    provider,
                    job.options.target_schema(),
                    job.options.instructions,
                    job.settings.llm.max_retries,
                    date_order,
                    images,
                    job.settings.llm.image_tokens,
                )
                self._update(job, status=JobStatus.LINKING)
                result = link_sources(document, result, job.settings.linking, date_order)
                self.store.write_model(job.id, RESULT_JSON, result)
                self._remember((job.id, RESULT_JSON), result)
            self._update(job, status=JobStatus.DONE)
            self._index_invoice(job)
        except Exception as e:  # report any failure on the job instead of losing it
            log.exception("job %s failed", job.id)
            self._update(job, status=JobStatus.FAILED, error=f"{type(e).__name__}: {e}")
