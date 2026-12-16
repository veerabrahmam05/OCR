"""FastAPI app. Run from backend/:  uv run uvicorn ocr_pipeline.api.app:app --reload"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Literal, get_args

import pymupdf
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from ocr_pipeline.api.jobs import (
    PDF_LOCK,
    ApprovalBlocked,
    CorrectionError,
    JobManager,
    ProviderFactory,
)
from ocr_pipeline.api.options import JobOptions
from ocr_pipeline.api.views import (
    ApprovalRequest,
    CorrectionBatch,
    EmailMessageView,
    EmailStatusView,
    ExportRequest,
    ExportView,
    InvoiceList,
    InvoiceRowView,
    JobDetail,
    JobSummary,
    ProviderInfo,
    RejectionRequest,
    SchemaInfo,
    SettingsView,
    VendorChoice,
    VendorDetailView,
    VendorInvoiceView,
    VendorSummaryView,
)
from ocr_pipeline.config import (
    AnthropicSettings,
    DateOrder,
    ExtractionSettings,
    PageImages,
    Settings,
    load_settings,
)
from ocr_pipeline.extract import OcrEngine
from ocr_pipeline.invoices.export import to_json, to_zip
from ocr_pipeline.invoices.intake import EmailIntake
from ocr_pipeline.llm import create_provider
from ocr_pipeline.schemas import BUILTIN_SCHEMAS


def create_app(
    settings: Settings | None = None,
    provider_factory: ProviderFactory = create_provider,
    engine: OcrEngine | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    manager = JobManager(settings, provider_factory, engine)
    intake = EmailIntake(settings.email, manager)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        intake.start()
        yield
        intake.stop()
        manager.shutdown()

    app = FastAPI(title="OCR pipeline", version="0.1.0", lifespan=lifespan)
    app.state.manager = manager
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    def get_job(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
        return job

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/settings", response_model=SettingsView)
    def get_settings() -> SettingsView:
        llm = settings.llm
        return SettingsView(
            providers=[
                ProviderInfo(name=name, default_model=getattr(llm, name).model, configured=bool(getattr(llm, name).model))
                for name in ("anthropic", "openai", "ollama")
            ],
            default_provider=llm.provider,
            efforts=list(get_args(AnthropicSettings.model_fields["effort"].annotation)),
            default_effort=llm.anthropic.effort,
            quality_threshold=settings.classifier.quality_threshold,
            table_formats=list(get_args(ExtractionSettings.model_fields["table_format"].annotation)),
            default_table_format=settings.extraction.table_format,
            schemas=list(BUILTIN_SCHEMAS),
            date_orders=list(get_args(DateOrder)),
            default_date_order=settings.documents.date_order,
            page_image_modes=list(get_args(PageImages)),
            default_page_images=settings.llm.page_images,
            max_upload_mb=settings.api.max_upload_mb,
            page_image_max_dpi=settings.api.page_image_max_dpi,
        )

    @app.get("/schemas", response_model=list[SchemaInfo])
    def list_schemas() -> list[SchemaInfo]:
        return [SchemaInfo(name=n, json_schema=m.model_json_schema()) for n, m in BUILTIN_SCHEMAS.items()]

    @app.post("/jobs", response_model=JobSummary, status_code=status.HTTP_202_ACCEPTED)
    async def create_job(
        file: UploadFile = File(..., description="PDF to process"),
        options: str = Form("{}", description="JobOptions as a JSON string"),
    ) -> JobSummary:
        try:
            opts = JobOptions.model_validate(json.loads(options))
        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            if isinstance(e, ValidationError):
                # Only JSON-safe parts: ctx can hold the raw exception object.
                detail = [{"loc": err["loc"], "msg": err["msg"], "type": err["type"]} for err in e.errors()]
            else:
                detail = f"options is not valid JSON: {e}"
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail) from e

        limit = int(settings.api.max_upload_mb * 1024 * 1024)
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE, f"file exceeds {settings.api.max_upload_mb} MB"
            )
        if b"%PDF-" not in data[:1024]:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "file is not a PDF")

        try:
            job = manager.submit(file.filename or "upload.pdf", data, opts)
        except ValueError as e:  # provider misconfiguration, e.g. no Ollama model set
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e
        return JobSummary.of(job)

    @app.get("/jobs", response_model=list[JobSummary])
    def list_jobs() -> list[JobSummary]:
        return [JobSummary.of(j) for j in manager.list()]

    def detail(job, include_words: bool = False) -> JobDetail:
        return JobDetail.of(
            job, manager.document(job), manager.result(job), include_words, manager.invoice_links(job), manager.review(job)
        )

    @app.get("/jobs/{job_id}", response_model=JobDetail)
    def job_detail(job_id: str, include_words: bool = False) -> JobDetail:
        return detail(get_job(job_id), include_words)

    @app.put("/jobs/{job_id}/corrections", response_model=JobDetail)
    def save_corrections(job_id: str, body: CorrectionBatch) -> JobDetail:
        """Save corrected or filled-in values, all or none.

        The data with every change applied must still match the job's schema. A
        value equal to the extracted one removes that field's correction. On a 422,
        ``detail`` lists ``{"loc": [field], "msg": reason}`` per rejected field.
        """
        job = get_job(job_id)
        try:
            manager.correct(job, [(c.field, c.value) for c in body.changes])
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        except CorrectionError as e:
            detail_ = [{"loc": [f] if f else [], "msg": m, "type": "correction"} for f, m in e.errors]
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail_) from e
        return detail(job)

    @app.delete("/jobs/{job_id}/corrections", response_model=JobDetail)
    def revert_field(job_id: str, field: str = Query(..., min_length=1)) -> JobDetail:
        """Undo the correction of one field: it shows the extracted value again."""
        job = get_job(job_id)
        try:
            reverted = manager.revert(job, field)
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        if not reverted:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"{field!r} has no correction")
        return detail(job)

    def invoice_job(job_id: str):
        job = get_job(job_id)
        if manager.invoice_links(job) is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "not an invoice job with extracted data")
        return job

    def editable_invoice_job(job_id: str):
        job = invoice_job(job_id)
        try:
            manager.require_editable(job)  # approved and rejected invoices are locked
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return job

    @app.put("/jobs/{job_id}/vendor", response_model=JobDetail)
    def choose_vendor(job_id: str, body: VendorChoice) -> JobDetail:
        """Confirm or change the invoice's vendor: give an existing ``vendor_id`` or a new ``name``."""
        job = editable_invoice_job(job_id)
        try:
            manager.invoices.set_vendor(job.id, body.vendor_id, body.name)
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        except LookupError as e:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
        return detail(job)

    @app.put("/jobs/{job_id}/duplicates/{other_id}/dismissal", response_model=JobDetail)
    def dismiss_duplicate(job_id: str, other_id: str) -> JobDetail:
        """Say that another invoice looked at is not a duplicate of this one."""
        job = editable_invoice_job(job_id)
        get_job(other_id)
        manager.invoices.dismiss(job.id, other_id)
        return detail(job)

    @app.delete("/jobs/{job_id}/duplicates/{other_id}/dismissal", response_model=JobDetail)
    def restore_duplicate(job_id: str, other_id: str) -> JobDetail:
        """Undo a dismissal: the other invoice is shown as a possible duplicate again."""
        job = editable_invoice_job(job_id)
        manager.invoices.restore(job.id, other_id)
        return detail(job)

    @app.post("/jobs/{job_id}/approve", response_model=JobDetail)
    def approve_invoice(job_id: str, body: ApprovalRequest | None = None) -> JobDetail:
        """Approve an invoice, which locks it. If checks fail or an exact duplicate is undismissed,
        the answer is 409 listing them, unless ``override_note`` says why to approve anyway."""
        job = invoice_job(job_id)
        try:
            manager.approve(job, body.override_note if body else None)
        except ApprovalBlocked as e:
            detail_ = [{"loc": b.fields, "msg": b.message, "type": "blocked"} for b in e.blockers]
            raise HTTPException(status.HTTP_409_CONFLICT, detail_) from e
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return detail(job)

    @app.post("/jobs/{job_id}/reject", response_model=JobDetail)
    def reject_invoice(job_id: str, body: RejectionRequest) -> JobDetail:
        """Reject an invoice, with the reason. Rejected invoices are ignored when looking for duplicates."""
        job = invoice_job(job_id)
        try:
            manager.reject(job, body.reason)
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return detail(job)

    @app.post("/jobs/{job_id}/reopen", response_model=JobDetail)
    def reopen_invoice(job_id: str) -> JobDetail:
        """Put an approved or rejected invoice back to waiting for review, so it can be changed."""
        job = invoice_job(job_id)
        try:
            manager.reopen(job)
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return detail(job)

    @app.get("/invoices", response_model=InvoiceList)
    def list_invoices(
        status_: Literal["needs_review", "approved", "rejected", "exported"] | None = Query(None, alias="status"),
        q: str | None = Query(None, max_length=200, description="file name, vendor or invoice number"),
        sort: Literal["recent", "due", "date", "total", "vendor"] = "recent",
    ) -> InvoiceList:
        """The review queue: finished invoices with their status, newest first unless sorted otherwise."""
        rows = manager.invoices.list_invoices(status_, q, sort)
        return InvoiceList(
            items=[InvoiceRowView(**vars(r)) for r in rows], counts=manager.invoices.status_counts()
        )

    def email_status() -> EmailStatusView:
        s = intake.status()
        return EmailStatusView(
            enabled=s.enabled,
            last_poll_at=s.last_poll_at,
            last_error=s.last_error,
            last_imported=s.last_imported,
            recent=[
                EmailMessageView(sender=m.sender, subject=m.subject, outcome=m.outcome, job_ids=m.job_ids, handled_at=m.handled_at)
                for m in s.recent
            ],
        )

    @app.get("/email", response_model=EmailStatusView)
    def get_email() -> EmailStatusView:
        """Invoice intake by email: whether it is on, when it last looked, and what it did with recent mail."""
        return email_status()

    @app.post("/email/poll", response_model=EmailStatusView)
    def poll_email() -> EmailStatusView:
        """Look at the mailbox now instead of waiting for the next check."""
        if not settings.email.enabled:
            raise HTTPException(status.HTTP_409_CONFLICT, "email intake is switched off (email.enabled)")
        intake.poll()
        return email_status()

    @app.post("/exports", response_model=ExportView, status_code=status.HTTP_201_CREATED)
    def create_export(body: ExportRequest | None = None) -> ExportView:
        """Export approved invoices (all of them, or ``job_ids``). They become "exported" and stay locked."""
        try:
            export = manager.create_export(body.job_ids if body else None)
        except LookupError as e:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return ExportView(id=export.id, created_at=export.created_at, count=len(export.job_ids))

    @app.get("/exports", response_model=list[ExportView])
    def list_exports() -> list[ExportView]:
        return [ExportView(id=e.id, created_at=e.created_at, count=len(e.job_ids)) for e in manager.invoices.exports()]

    @app.get(
        "/exports/{export_id}/download",
        response_class=Response,
        responses={200: {"content": {"application/zip": {}, "application/json": {}}}},
    )
    def download_export(export_id: int, file_format: Literal["csv", "json"] = Query("csv", alias="format")) -> Response:
        """The export as a ZIP of ``invoices.csv`` and ``lines.csv``, or as one JSON file.

        Built from the locked data, so downloading again gives the same file.
        """
        export = manager.invoices.export(export_id)
        if export is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "export not found")
        records = manager.export_records(export)
        name = f"invoices-export-{export.id}-{export.created_at:%Y%m%d}"
        if file_format == "json":
            content, media, extension = to_json(records, export.id, export.created_at), "application/json", "json"
        else:
            content, media, extension = to_zip(records), "application/zip", "zip"
        return Response(
            content=content,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{name}.{extension}"'},
        )

    @app.get("/vendors", response_model=list[VendorSummaryView])
    def list_vendors() -> list[VendorSummaryView]:
        return [VendorSummaryView(**vars(s.vendor), invoice_count=s.invoice_count) for s in manager.invoices.vendors()]

    @app.get("/vendors/{vendor_id}", response_model=VendorDetailView)
    def vendor_detail(vendor_id: int) -> VendorDetailView:
        found = manager.invoices.vendor_invoices(vendor_id)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "vendor not found")
        vendor, invoices = found
        return VendorDetailView(**vars(vendor), invoices=[VendorInvoiceView(**vars(i)) for i in invoices])

    @app.post("/jobs/{job_id}/rerun", response_model=JobDetail)
    def rerun_job(job_id: str) -> JobDetail:
        """Process a failed job again with the current server settings. Same job, same file."""
        job = get_job(job_id)
        try:
            manager.rerun(job)
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        return detail(job)

    @app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_job(job_id: str) -> Response:
        get_job(job_id)
        try:
            manager.delete(job_id)
        except RuntimeError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get(
        "/jobs/{job_id}/pages/{page_number}/image",
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
    )
    def page_image(job_id: str, page_number: int, dpi: int = Query(110, ge=36)) -> Response:
        """PNG of a page, in the same coordinate system as every bbox in the job.

        Box coordinates are PDF points (1/72 inch): multiply by dpi/72 for pixels.
        """
        job = get_job(job_id)
        # Available once text extraction finished, even if the LLM step later failed.
        path = manager.processed_pdf_path(job)
        if path is None or job.page_count is None:
            raise HTTPException(status.HTTP_409_CONFLICT, f"page images not ready (status: {job.status})")
        if not 1 <= page_number <= job.page_count:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "page not found")
        dpi = min(dpi, settings.api.page_image_max_dpi)
        with PDF_LOCK, pymupdf.open(path) as doc:
            png = doc[page_number - 1].get_pixmap(dpi=dpi).tobytes("png")
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    return app


def __getattr__(name: str):
    # `uvicorn ocr_pipeline.api.app:app` builds the app lazily, so importing this
    # module (e.g. in tests) does not load config or start a worker pool.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
