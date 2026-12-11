"""Local Tesseract OCR helper for scanned PDF pages rendered via PyMuPDF."""

from __future__ import annotations

import io
import logging
import shutil
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)

_WINDOWS_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


class OCRUnavailableError(Exception):
    """Raised when Tesseract OCR binary is not installed or cannot be located."""


def resolve_tesseract_cmd(configured_cmd: Optional[str] = None) -> Optional[str]:
    """Locate the local Tesseract OCR executable without invoking external services."""
    if configured_cmd:
        candidate = Path(configured_cmd)
        if candidate.exists() and candidate.is_file():
            return str(candidate)

    in_path = shutil.which("tesseract")
    if in_path:
        return in_path

    for win_path in _WINDOWS_TESSERACT_PATHS:
        if win_path.exists() and win_path.is_file():
            return str(win_path)

    return None


def is_tesseract_available(configured_cmd: Optional[str] = None) -> bool:
    """Return True if a local Tesseract OCR binary is available."""
    return resolve_tesseract_cmd(configured_cmd) is not None


def ocr_pdf_page(
    page: fitz.Page,
    languages: str = "eng",
    dpi: int = 200,
    configured_cmd: Optional[str] = None,
) -> str:
    """
    Render a PyMuPDF page to an in-memory PNG image and run local Tesseract OCR.

    Raises OCRUnavailableError when Tesseract is not installed.
    """
    tesseract_exe = resolve_tesseract_cmd(configured_cmd)
    if not tesseract_exe:
        raise OCRUnavailableError(
            "Tesseract OCR is not installed. Install Tesseract OCR locally to process scanned PDFs."
        )

    pytesseract.pytesseract.tesseract_cmd = tesseract_exe
    scale = max(1.0, float(dpi) / 72.0)
    matrix = fitz.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    try:
        text = pytesseract.image_to_string(image, lang=(languages or "eng").strip())
        return (text or "").strip()
    finally:
        image.close()
