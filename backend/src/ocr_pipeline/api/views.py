"""Response models (what the API returns, as opposed to internal job state)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ocr_pipeline.api.jobs import CorrectedResult, Job, JobStatus, ReviewInfo
from ocr_pipeline.api.options import JobOptions
from ocr_pipeline.invoices import InvoiceCheck, check_invoice
from ocr_pipeline.invoices.registry import (
    Duplicate,
    Vendor,
    VendorLink,
)
from ocr_pipeline.models.document import ExtractedDocument
from ocr_pipeline.models.extraction import Correction, ExtractionResult


class JobSummary(BaseModel):
    id: str
    filename: str
    status: JobStatus
    error: str | None
    created_at: datetime
    updated_at: datetime
    page_count: int | None

    @classmethod
    def of(cls, job: Job) -> JobSummary:
        return cls(
            id=job.id,
            filename=job.filename,
            status=job.status,
            error=job.error,
            created_at=job.created_at,
            updated_at=job.updated_at,
            page_count=job.page_count,
        )


class EmptyFieldView(BaseModel):
    """A schema field without a value that the user may fill in."""

    field: str
    type: str  # string | number | integer | boolean
    format: str | None = None  # e.g. "date"


class VendorRef(BaseModel):
    id: int
    name: str
    tax_id: str | None

    @classmethod
    def of(cls, vendor: Vendor | None) -> VendorRef | None:
        return cls(id=vendor.id, name=vendor.name, tax_id=vendor.tax_id) if vendor else None


class VendorLinkView(BaseModel):
    """Who the invoice is from. Unconfirmed matches are the app's guess, for a reviewer to check."""

    vendor: VendorRef | None
    confirmed: bool  # a reviewer chose or confirmed it
    suggestion: VendorRef | None  # a similar vendor that was not matched automatically


class DuplicateView(BaseModel):
    """An invoice that looks like this one."""

    job_id: str
    filename: str
    level: Literal["exact", "likely", "possible"]
    reason: str
    dismissed: bool  # a reviewer said these are not duplicates
    invoice_number: str | None
    invoice_date: str | None
    total: float | None
    currency: str | None


class VendorSummaryView(VendorRef):
    invoice_count: int


class VendorInvoiceView(BaseModel):
    job_id: str
    filename: str
    invoice_number: str | None
    invoice_date: str | None
    total: float | None
    currency: str | None


class VendorDetailView(VendorRef):
    invoices: list[VendorInvoiceView]


class VendorChoice(BaseModel):
    """The reviewer's vendor for an invoice: an existing one, or a new one by name."""

    vendor_id: int | None = None
    name: str | None = Field(None, max_length=300)


class BlockerView(BaseModel):
    """Something that stops the invoice being approved without an override note."""

    kind: Literal["check", "duplicate"]
    message: str
    fields: list[str]  # fields to look at, for a check


class EventView(BaseModel):
    kind: str  # extracted, corrected, vendor_changed, duplicate_dismissed, approved, rejected, reopened, ...
    detail: dict[str, Any]
    created_at: datetime


class ReviewView(BaseModel):
    status: str  # needs_review | approved | rejected | exported
    note: str | None  # the reason for a rejection, or why approval went ahead despite blockers
    decided_at: datetime | None
    blockers: list[BlockerView]  # only while it waits for review
    events: list[EventView]  # oldest first

    @classmethod
    def of(cls, info: ReviewInfo) -> ReviewView:
        return cls(
            status=info.review.status,
            note=info.review.note,
            decided_at=info.review.decided_at,
            blockers=[BlockerView(**vars(b)) for b in info.blockers],
            events=[EventView(**vars(e)) for e in info.events],
        )


class ApprovalRequest(BaseModel):
    # Needed to approve an invoice that has blockers; it is kept in the invoice's history.
    override_note: str | None = Field(None, max_length=2000)


class RejectionRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=2000)


class EmailMessageView(BaseModel):
    sender: str | None
    subject: str | None
    outcome: str  # imported | partly_imported | no_pdf | sender_not_allowed | too_large | duplicate_file
    job_ids: list[str]
    handled_at: datetime


class EmailStatusView(BaseModel):
    enabled: bool
    last_poll_at: datetime | None
    last_error: str | None
    last_imported: int
    recent: list[EmailMessageView]


class ExportRequest(BaseModel):
    # Which invoices to export; leave it out for every approved invoice that was not exported yet.
    job_ids: list[str] | None = Field(None, min_length=1, max_length=2000)


class ExportView(BaseModel):
    id: int
    created_at: datetime
    count: int


class InvoiceRowView(BaseModel):
    job_id: str
    filename: str
    status: str
    vendor_id: int | None
    vendor_name: str | None
    invoice_number: str | None
    invoice_date: str | None
    due_date: str | None
    total: float | None
    currency: str | None
    check_errors: int  # failed checks that block approval
    check_warnings: int
    created_at: datetime


class InvoiceList(BaseModel):
    items: list[InvoiceRowView]
    counts: dict[str, int]  # invoices per status, whatever the filters


class JobDetail(JobSummary):
    options: JobOptions
    document: ExtractedDocument | None
    # result.data has the user's corrections applied; original_data is the LLM's output.
    result: ExtractionResult | None
    original_data: dict[str, Any] | None
    corrections: list[Correction]
    empty_fields: list[EmptyFieldView]
    # Consistency checks on the corrected data; only for jobs using the built-in invoice schema.
    invoice_checks: list[InvoiceCheck] | None = None
    # Vendor and look-alike invoices; also only for invoice jobs that have data.
    vendor: VendorLinkView | None = None
    duplicates: list[DuplicateView] | None = None
    review: ReviewView | None = None

    @classmethod
    def of(
        cls,
        job: Job,
        document: ExtractedDocument | None,
        result: CorrectedResult | None,
        include_words: bool = False,
        links: tuple[VendorLink, list[Duplicate]] | None = None,
        review: ReviewInfo | None = None,
    ) -> JobDetail:
        if document is not None and not include_words:
            # Word lists are large and only needed for custom highlighting;
            # source boxes are already resolved in result.sources[].verification.
            document = document.model_copy(
                update={"pages": [p.model_copy(update={"words": []}) for p in document.pages]}
            )
        return cls(
            **JobSummary.of(job).model_dump(),
            options=job.options,
            document=document,
            result=result.result if result else None,
            original_data=result.original_data if result else None,
            corrections=result.corrections if result else [],
            empty_fields=[EmptyFieldView(**vars(e)) for e in result.empty_fields] if result else [],
            invoice_checks=(
                check_invoice(result.result.data) if result and job.options.schema_name == "invoice" else None
            ),
            vendor=(
                VendorLinkView(
                    vendor=VendorRef.of(links[0].vendor),
                    confirmed=links[0].confirmed,
                    suggestion=VendorRef.of(links[0].suggestion),
                )
                if links
                else None
            ),
            duplicates=[DuplicateView(**vars(d)) for d in links[1]] if links else None,
            review=ReviewView.of(review) if review else None,
        )


class CorrectionRequest(BaseModel):
    field: str = Field(min_length=1, max_length=500)  # JSON path, e.g. "line_items[0].amount"
    value: str | int | float | bool | None


class CorrectionBatch(BaseModel):
    """Corrections saved together: all are applied, or none."""

    changes: list[CorrectionRequest] = Field(min_length=1, max_length=500)


class ProviderInfo(BaseModel):
    name: str
    default_model: str
    configured: bool  # False e.g. for Ollama without a model set


class SettingsView(BaseModel):
    """Defaults and allowed values the UI needs to build its option controls."""

    providers: list[ProviderInfo]
    default_provider: str
    efforts: list[str]
    default_effort: str
    quality_threshold: float
    table_formats: list[str]
    default_table_format: str
    schemas: list[str]
    date_orders: list[str]
    default_date_order: str
    page_image_modes: list[str]
    default_page_images: str
    max_upload_mb: float
    page_image_max_dpi: int


class SchemaInfo(BaseModel):
    name: str
    json_schema: dict[str, Any]
