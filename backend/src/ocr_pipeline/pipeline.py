"""Pipeline entry points: PDF -> per-page Markdown -> LLM-extracted data."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pymupdf
from pydantic import BaseModel

from ocr_pipeline.classify import classify_document
from ocr_pipeline.config import LLMSettings, Settings, load_settings
from ocr_pipeline.extract import OcrEngine, create_engine, extract_pages
from ocr_pipeline.linking import link_sources
from ocr_pipeline.llm import LLMProvider, create_provider, extract
from ocr_pipeline.llm.extractor import image_pages
from ocr_pipeline.llm.providers import PageImage
from ocr_pipeline.models.document import ExtractedDocument
from ocr_pipeline.models.extraction import ExtractionResult


def _open(source: str | Path | bytes) -> tuple[pymupdf.Document, str]:
    if isinstance(source, bytes):
        doc, name = pymupdf.open(stream=source, filetype="pdf"), "<bytes>"
    else:
        doc, name = pymupdf.open(source), str(source)
    if not doc.is_pdf:
        doc.close()
        raise ValueError(f"not a PDF: {name}")
    return doc, name


StageCallback = Callable[[str], None]


def read_pdf(
    source: str | Path | bytes,
    settings: Settings | None = None,
    engine: OcrEngine | None = None,
    on_stage: StageCallback | None = None,
    keep_processed_pdf: bool = False,
) -> tuple[ExtractedDocument, bytes | None]:
    """Classify every page, OCR the ones that need it, and extract Markdown.

    The source file is never modified; OCR happens on an in-memory copy. With
    ``keep_processed_pdf`` that copy is returned too: it has the OCR text layer and
    no page rotation, so rendering it matches every bbox in the result.
    """
    settings = settings or load_settings()
    engine = engine or create_engine(settings.ocr)
    stage = on_stage or (lambda _: None)

    doc, name = _open(source)
    with doc:
        stage("classifying")
        classifications = classify_document(doc, settings.classifier)
        stage("extracting_text")
        pages = extract_pages(doc, classifications, engine, settings.extraction)
        document = ExtractedDocument(source=name, page_count=doc.page_count, pages=pages)
        return document, (doc.tobytes(garbage=1) if keep_processed_pdf else None)


def process_pdf(
    source: str | Path | bytes,
    settings: Settings | None = None,
    engine: OcrEngine | None = None,
) -> ExtractedDocument:
    """Like :func:`read_pdf`, returning only the extracted document.

    Pass ``engine`` to reuse one across many PDFs (batch processing).
    """
    return read_pdf(source, settings, engine)[0]


def extract_from_pdf(
    source: str | Path | bytes,
    schema: type[BaseModel] | dict | None = None,
    instructions: str | None = None,
    settings: Settings | None = None,
    engine: OcrEngine | None = None,
    provider: LLMProvider | None = None,
) -> tuple[ExtractedDocument, ExtractionResult]:
    """Full pipeline: PDF -> per-page Markdown -> LLM-extracted data with sources."""
    settings = settings or load_settings()
    document, processed = read_pdf(source, settings, engine, keep_processed_pdf=True)
    provider = provider or create_provider(settings.llm)
    images = page_images_for(document, processed, settings.llm)
    if images:
        provider.check_images()
    date_order = settings.documents.date_order
    result = extract(
        document, provider, schema, instructions, settings.llm.max_retries, date_order,
        images, settings.llm.image_tokens,
    )  # fmt: skip
    return document, link_sources(document, result, settings.linking, date_order)


def page_images_for(document: ExtractedDocument, processed_pdf: bytes | str | Path, llm: LLMSettings) -> dict[int, PageImage]:
    """Images of the pages ``llm.page_images`` selects (none when it is "off")."""
    pages = image_pages(document, llm.page_images)
    if not pages:
        return {}
    return render_page_images(processed_pdf, pages, llm.image_dpi, llm.image_max_side)


def render_page_images(
    pdf: bytes | str | Path,
    page_numbers: list[int],
    dpi: int = 150,
    max_side: int = 1568,
    jpeg_quality: int = 80,
) -> dict[int, PageImage]:
    """JPEG images of the given pages (1-based), for a model to look at.

    Render the processed PDF: OCR'd scans there are already straightened and upright.
    Not thread-safe (PyMuPDF): callers serialise PDF work.
    """
    out: dict[int, PageImage] = {}
    doc, _ = _open(pdf)
    with doc:
        for n in page_numbers:
            page = doc[n - 1]
            zoom = min(dpi / 72, max_side / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            out[n] = PageImage(page_number=n, data=pix.tobytes("jpg", jpg_quality=jpeg_quality))
    return out
