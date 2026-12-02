"""Image clean-up applied to the copy of a page that is sent to OCR.

The page itself is never modified by these functions.
"""

from __future__ import annotations

import numpy as np
import pymupdf

DARK_THRESHOLD = 200  # gray value; < 200 also catches anti-aliased line edges


def _long_runs(dark: np.ndarray, k: int) -> np.ndarray:
    """Mask of pixels lying on a horizontal run of at least ``k`` dark pixels."""
    h, w = dark.shape
    if k > w:
        return np.zeros_like(dark)
    cs = np.zeros((h, w + 1), dtype=np.int32)
    np.cumsum(dark, axis=1, out=cs[:, 1:])
    starts = (cs[:, k:] - cs[:, :-k]) == k  # window [i, i+k) is fully dark
    cover = np.zeros((h, w + 1), dtype=np.int32)
    cover[:, : w - k + 1] += starts
    cover[:, k:] -= starts
    return np.cumsum(cover, axis=1)[:, :w] > 0


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    """Dilate a boolean mask by ``r`` pixels (square neighbourhood)."""
    import cv2

    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def remove_ruling_lines(pix: pymupdf.Pixmap, min_length_pt: float) -> pymupdf.Pixmap:
    """Whiten long horizontal and vertical lines (table rulings, underlines).

    Tesseract's page segmentation breaks on ruled table cells: in testing it
    dropped every data row of a simple ruled invoice table. With the rulings
    removed it read the same table perfectly.
    """
    gray = pymupdf.Pixmap(pymupdf.csGRAY, pix) if pix.colorspace.n != 1 else pix
    a = np.frombuffer(gray.samples, dtype=np.uint8).reshape(gray.height, gray.width).copy()
    k = max(1, round(min_length_pt * pix.xres / 72))
    dark = a < DARK_THRESHOLD
    lines = _long_runs(dark, k) | _long_runs(dark.T, k).T
    # Widen the mask a little: the ragged edge pixels of a scanned line are too short
    # to be runs themselves, and Tesseract reads the dashes they leave as | ' ! marks.
    r = max(1, round(2 * pix.xres / 300))
    lines = _grow(lines, r)
    a[lines] = 255
    out = pymupdf.Pixmap(pymupdf.csGRAY, gray.width, gray.height, a.tobytes(), False)
    out.set_dpi(pix.xres, pix.yres)
    return out


def to_rgb(pix: pymupdf.Pixmap) -> pymupdf.Pixmap:
    """Tesseract via ``pdfocr_tobytes`` silently returns no text for grayscale input."""
    if pix.colorspace is not None and pix.colorspace.n == 3 and not pix.alpha:
        return pix
    rgb = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if rgb.alpha:
        rgb = pymupdf.Pixmap(rgb, 0)
    rgb.set_dpi(pix.xres, pix.yres)
    return rgb


# --- scan clean-up for OCR (deskew, orientation, denoise, binarize) -------------------

# Arrays below are 2-D uint8 grayscale images (0 = black, 255 = white) unless noted.


def gray_array(pix: pymupdf.Pixmap) -> np.ndarray:
    gray = pymupdf.Pixmap(pymupdf.csGRAY, pix) if pix.colorspace.n != 1 or pix.alpha else pix
    return np.frombuffer(gray.samples, dtype=np.uint8).reshape(gray.height, gray.width).copy()


def array_pixmap(a: np.ndarray, dpi: float) -> pymupdf.Pixmap:
    """Gray (h, w) or RGB (h, w, 3) uint8 array to a pixmap with the given resolution."""
    a = np.ascontiguousarray(a)
    cs = pymupdf.csGRAY if a.ndim == 2 else pymupdf.csRGB
    pix = pymupdf.Pixmap(cs, a.shape[1], a.shape[0], a.tobytes(), False)
    pix.set_dpi(round(dpi), round(dpi))
    return pix


def pixmap_array(pix: pymupdf.Pixmap) -> np.ndarray:
    """Gray or RGB array of a pixmap (alpha dropped, other colorspaces converted to RGB)."""
    if pix.colorspace is not None and pix.colorspace.n == 1 and not pix.alpha:
        return gray_array(pix)
    rgb = to_rgb(pix)
    return np.frombuffer(rgb.samples, dtype=np.uint8).reshape(rgb.height, rgb.width, 3).copy()


def _ink_mask(gray: np.ndarray, width: int = 1000) -> np.ndarray:
    """Small binary image of the dark (text) pixels, for angle estimation."""
    import cv2

    scale = min(1.0, width / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def _rotate(a: np.ndarray, angle: float, fill: int | tuple = 255) -> np.ndarray:
    """Rotate counter-clockwise by ``angle`` degrees about the centre, same canvas size."""
    import cv2

    h, w = a.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    if a.ndim == 3 and isinstance(fill, int):
        fill = (fill, fill, fill)
    return cv2.warpAffine(
        a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill
    )


def _line_sharpness(ink: np.ndarray, angle: float) -> tuple[float, float]:
    """How crisp the text lines are after rotating by ``angle``, along rows and columns.

    Straight text lines give rows that are either full of ink or empty; tilted lines
    smear the ink over many rows. Measured as the squared coefficient of variation of
    the row (and column) sums, which is comparable between the two directions.
    """
    r = _rotate(ink, angle, fill=0).astype(np.float64)

    def crisp(sums: np.ndarray) -> float:
        m = sums.mean()
        return float(sums.var() / (m * m)) if m else 0.0

    return crisp(r.sum(axis=1)), crisp(r.sum(axis=0))


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0) -> tuple[float, bool]:
    """(angle, sideways): degrees to rotate by (counter-clockwise) to level the text,
    and whether the text lines then run vertically (a page scanned sideways)."""
    ink = _ink_mask(gray)
    if ink.mean() < 0.5:  # (out of 255) practically blank: nothing to level
        return 0.0, False

    def search(angles: np.ndarray, axis: int) -> tuple[float, float]:
        scores = [_line_sharpness(ink, a)[axis] for a in angles]
        k = int(np.argmax(scores))
        return float(angles[k]), scores[k]

    coarse = np.arange(-max_angle, max_angle + 1e-9, 0.5)
    best = []
    for axis in (0, 1):  # 0: horizontal text lines, 1: vertical ones
        angle, _ = search(coarse, axis)
        fine = np.arange(angle - 0.5, angle + 0.5 + 1e-9, 0.1)
        best.append(search(fine, axis))
    sideways = best[1][1] > best[0][1]
    return round(best[int(sideways)][0], 1), sideways


def deskew(a: np.ndarray, angle: float) -> np.ndarray:
    return a if angle == 0 else _rotate(a, angle)


def turn(a: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate by a multiple of 90 degrees clockwise (the canvas changes shape)."""
    return np.ascontiguousarray(np.rot90(a, k=-(degrees // 90) % 4))


def _odd(n: float) -> int:
    return max(3, int(n) | 1)


def clean_for_ocr(gray: np.ndarray, dpi: float, denoise: bool = True, binarize: bool = True) -> np.ndarray:
    """Even out lighting, remove grain and specks, and make the image black on white.

    Tested on synthetic grainy scans: a light blur plus a global (Otsu) threshold
    kept every word; adaptive thresholding turned grain into fake glyphs.
    """
    import cv2

    scale = dpi / 300
    out = gray
    if binarize:
        # Divide by the background (text removed by a large closing) so shadows and
        # uneven phone-photo lighting do not end up black after thresholding.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(61 * scale),) * 2)
        background = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
        out = cv2.divide(out, background, scale=255)
    if denoise:
        out = cv2.medianBlur(out, 3)  # salt-and-pepper
        out = cv2.GaussianBlur(out, (_odd(5 * scale),) * 2, 0)  # grain
    if binarize:
        _, out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if denoise:
            out = _drop_specks(out, max_area=max(2, round(scale**2 * 4)))
    return out


def _drop_specks(binary: np.ndarray, max_area: int) -> np.ndarray:
    """Whiten isolated dark blobs smaller than ``max_area`` pixels (dust, noise)."""
    import cv2

    _, labels, stats, _ = cv2.connectedComponentsWithStats(255 - binary, connectivity=8)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= max_area)
    small = small[small != 0]  # label 0 is the background
    out = binary.copy()
    out[np.isin(labels, small)] = 255
    return out
