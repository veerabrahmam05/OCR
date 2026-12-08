"""Response models (what the API returns, as opposed to internal job state)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from ocr_pipeline.api.jobs import CorrectedResult, Job, JobStatus
from ocr_pipeline.api.options import JobOptions
from ocr_pipeline.invoices import InvoiceCheck, check_invoice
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

    @classmethod
    def of(
        cls,
        job: Job,
        document: ExtractedDocument | None,
        result: CorrectedResult | None,
        include_words: bool = False,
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
