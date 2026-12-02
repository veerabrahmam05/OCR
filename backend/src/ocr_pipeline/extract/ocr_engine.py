"""OCR engines.

An engine replaces a page's text layer with OCR text, in place, on an in-memory
document. pymupdf4llm then reads that page like any other text page, so digital
and OCR pages flow through the same layout/Markdown code.

The ``ocr_page`` contract mirrors pymupdf4llm's ``ocr_function`` plugin hook, so
engines can be handed to pymupdf4llm directly later if we choose to.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pymupdf

from ocr_pipeline.config import OcrSettings
from ocr_pipeline.extract.preprocess import (
    array_pixmap,
    clean_for_ocr,
    deskew,
    estimate_skew,
    pixmap_array,
    remove_ruling_lines,
    to_rgb,
    turn,
)

log = logging.getLogger(__name__)

JPEG_QUALITY = 85  # straightened page images that replace the original scan


class OcrEngine(ABC):
    name: str

    @abstractmethod
    def ocr_page(self, page: pymupdf.Page) -> None:
        """Replace ``page``'s text layer with OCR text. Images and drawings are kept,
        except that a tilted or sideways scan may be replaced by a straightened copy."""


class TesseractEngine(OcrEngine):
    """Tesseract via PyMuPDF's built-in binding (the same call pymupdf4llm uses)."""

    name = "tesseract"

    def __init__(
        self,
        tessdata: str | Path | None,
        language: str = "eng",
        dpi: int = 300,
        remove_lines: bool = True,
        line_min_length_pt: float = 40.0,
        cleanup: OcrSettings | None = None,
    ):
        """``cleanup`` supplies the scan clean-up options (deskew, denoise, ...); None = off."""
        self.tessdata = self._resolve_tessdata(tessdata)
        self.language = language
        self.dpi = dpi
        self.remove_lines = remove_lines
        self.line_min_length_pt = line_min_length_pt
        self.cleanup = cleanup
        missing = [
            lang
            for lang in language.split("+")
            if not (self.tessdata / f"{lang}.traineddata").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Tesseract language data not found in {self.tessdata}: {', '.join(missing)}"
            )

    @staticmethod
    def _resolve_tessdata(tessdata: str | Path | None) -> Path:
        if tessdata is not None:
            path = Path(tessdata)
        else:
            try:
                path = Path(pymupdf.get_tessdata())
            except RuntimeError as e:
                raise FileNotFoundError(
                    "Tesseract tessdata not found. Set [ocr].tessdata_path in the config "
                    "or the TESSDATA_PREFIX environment variable."
                ) from e
        if not path.is_dir():
            raise FileNotFoundError(f"tessdata directory does not exist: {path}")
        return path

    def ocr_page(self, page: pymupdf.Page) -> None:
        page.remove_rotation()

        # 1. Render first, while every glyph is still visible. Broken-encoding text
        #    looks fine on screen; only its extracted text is garbage.
        pix = page.get_pixmap(dpi=self.dpi, annots=False)

        # 2. Drop the old text layer (garbage or stale OCR). Keep images and vectors.
        page.add_redact_annot(page.rect)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
            text=pymupdf.PDF_REDACT_TEXT_REMOVE,
        )

        # 3. OCR a cleaned copy into a one-page PDF (image + invisible text). If the
        #    scan had to be straightened or turned, the page image is replaced by the
        #    straightened one, so the text sits on what the user sees.
        data = self._ocr(pix) if self.cleanup is None else self._ocr_cleaned(page, pix)

        # 4. Keep only the OCR text and lay it over the page.
        with pymupdf.open("pdf", data) as ocr_doc:
            ocr_page = ocr_doc[0]
            ocr_page.add_redact_annot(ocr_page.rect)
            ocr_page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                text=pymupdf.PDF_REDACT_TEXT_NONE,
            )
            page.show_pdf_page(page.rect, ocr_doc, 0)

    def _ocr(self, pix: pymupdf.Pixmap) -> bytes:
        """OCR an image into a one-page PDF. Table rulings are erased from this copy
        only: Tesseract drops ruled cells."""
        if self.remove_lines:
            pix = remove_ruling_lines(pix, self.line_min_length_pt)
        return to_rgb(pix).pdfocr_tobytes(language=self.language, tessdata=str(self.tessdata))

    def _ocr_cleaned(self, page: pymupdf.Page, pix: pymupdf.Pixmap) -> bytes:
        import cv2

        c = self.cleanup
        image = pixmap_array(pix)
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        angle, sideways = estimate_skew(gray, c.max_skew_degrees) if c.deskew else (0.0, False)
        clean = clean_for_ocr(deskew(gray, angle), self.dpi, c.denoise, c.binarize)

        data, quarter = self._ocr_upright(clean, first=90 if sideways else 0)
        if angle or quarter:
            log.info("page %d: straightened by %.1f deg, turned %d deg", page.number + 1, angle, quarter)
            self._replace_image(page, turn(deskew(image, angle), quarter), quarter)
        return data

    def _ocr_upright(self, clean: np.ndarray, first: int = 0) -> tuple[bytes, int]:
        """OCR ``clean`` turned ``first`` degrees clockwise (90 for text running
        vertically); if that does not read as English, try the other turns.

        A turn is only taken if its text reads well: a page that is upright but
        simply not English (codes, names, garbage) must not be turned on a whim.
        Returns the OCR PDF and the clockwise turn it needed.
        """
        from ocr_pipeline.classify.quality import dictionary_ratio

        def reads_well(data: bytes) -> bool:
            ratio, _ = dictionary_ratio(_text(data), min_words=5)
            return ratio is not None and ratio >= self.cleanup.orientation_check_below

        if not self.cleanup.fix_orientation:
            first = 0
        data = self._ocr(array_pixmap(turn(clean, first), self.dpi))
        if not self.cleanup.fix_orientation or reads_well(data):
            return data, first
        for quarter in ((first + 180) % 360, (first + 90) % 360, (first + 270) % 360):
            candidate = self._ocr(array_pixmap(turn(clean, quarter), self.dpi))
            if reads_well(candidate):
                return candidate, quarter
        return data, first

    def _replace_image(self, page: pymupdf.Page, image: np.ndarray, quarter: int) -> None:
        """Make ``image`` (rendered at ``self.dpi``) the only content of ``page``."""
        page.add_redact_annot(page.rect)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
            text=pymupdf.PDF_REDACT_TEXT_REMOVE,
        )
        if quarter in (90, 270):  # portrait <-> landscape
            r = page.rect
            page.set_mediabox(pymupdf.Rect(0, 0, r.height, r.width))
        jpeg = array_pixmap(image, self.dpi).tobytes("jpg", jpg_quality=JPEG_QUALITY)
        page.insert_image(page.rect, stream=jpeg)


def _text(ocr_pdf: bytes) -> str:
    with pymupdf.open("pdf", ocr_pdf) as d:
        return d[0].get_text()


def create_engine(settings: OcrSettings) -> OcrEngine:
    if settings.engine == "tesseract":
        return TesseractEngine(
            settings.tessdata_path,
            settings.language,
            settings.dpi,
            remove_lines=settings.remove_table_lines,
            line_min_length_pt=settings.line_min_length_pt,
            cleanup=settings,
        )
    raise ValueError(f"unknown OCR engine: {settings.engine}")
